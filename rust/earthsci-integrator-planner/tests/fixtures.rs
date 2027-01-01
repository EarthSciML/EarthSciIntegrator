//! The plan fixtures of `tests/conformance/plans/fixtures/` (spec/plan.md
//! §9). Every case is planned with EarthSciASTDiff's bands; its `plan.json`
//! must validate against `spec/schemas/plan.schema.json`, and what each
//! case's `expected.md` lists is checked here (for
//! `cross_component_term/by-label`, the whole hand-written
//! `expected-plan.json`). Every case has a golden (`<case>.golden/`, written
//! by the Julia planner with `tools/plan-goldens.jl`): `plan.json` and
//! `derived/*.esm` must equal it byte for byte, and the Rust band values must
//! agree with its `validation/<op>.bandvalues.json` (§8.2). A missing golden
//! or band-value file is a harness error, and so is a fixture case missing
//! from `CASES`.

mod common;

use common::{band_values_file, compare_band_values, conformance, HandBands};
use earthsci_integrator_planner::astdiff::{AstDiffBands, FlatView};
use earthsci_integrator_planner::numeric::{self, Dofs};
use earthsci_integrator_planner::{jcs, plan, validation, Options, PlanError, Planned, Validate};
use serde_json::{json, Value};
use std::path::PathBuf;

const CASES: &[(&str, &str)] = &[
    ("array_product", "named"),
    ("column_contraction", "auto"),
    ("cross_component_term", "by-label"),
    ("cross_component_term", "by-owner"),
    ("cross_component_term", "by-readers"),
    ("emission_compose", "named"),
    ("forced_column", "named"),
    ("interp_slope", "named"),
    ("inverse_decay", "auto"),
    ("periodic_stencil", "auto"),
    ("periodic_stencil", "partitioned"),
    ("pointwise_chemistry", "auto"),
    ("pointwise_chemistry", "named"),
    ("reseact_shaped", "auto"),
    ("reseact_shaped", "named"),
    ("toy_advection_reaction", "strang"),
    ("unnamed_lift", "auto"),
    ("toy_photostationary_cells", "kvaerno4"),
    ("toy_robertson", "rodas4"),
    ("toy_robertson", "adjoint_rodas4"),
    ("field_source", "auto"),
    ("reseact_mini", "adjoint_fields"),
    ("reseact_mini", "adjoint_forcing"),
    ("reseact_mini", "adjoint_forcing_rosenbrock"),
    ("initial_condition", "auto"),
    ("initial_condition", "fields_only"),
    ("forcing_box", "tsit5"),
    ("forcing_box", "rosenbrock"),
    ("forcing_box", "backward_euler_linearized"),
    ("forcing_box", "imex_linearized"),
    ("initial_data", "all"),
    ("initial_data", "params_only"),
    ("initial_data", "fields_only"),
    ("initial_state", "data"),
    ("initial_state", "system_only"),
    ("initial_state", "system"),
    ("initial_state", "system_no_data"),
    ("reseact_mini", "adjoint_params"),
    ("reseact_mini", "adjoint_rosenbrock"),
    ("reseact_mini", "cell"),
    ("reseact_mini", "shard"),
    ("reseact_mini", "coupled"),
    ("reseact_mini", "coupled_rosenbrock"),
    ("toy_box_lcp", "newton"),
    ("toy_box_lcp", "ptc"),
    ("toy_cubic_roots", "newton"),
    ("toy_cubic_roots", "ptc"),
    ("toy_phase_joint", "ptc"),
    ("toy_phase_joint", "per_cell"),
    ("toy_robertson_dae", "rodas4"),
    ("toy_robertson_dae", "trbdf2"),
    ("toy_robertson_dae", "kvaerno4"),
    ("toy_robertson_dae", "inconsistent"),
    ("nested_default", "auto"),
    ("toy_picard_roots", "picard"),
    ("toy_picard_roots", "rel_change"),
    ("toy_picard_roots", "newton_rel_change"),
    ("toy_picard_roots", "l1_by_face"),
    ("toy_picard_roots", "underrelax_frozen"),
    ("toy_source_decay_map", "subcycle_own_resolution"),
    ("toy_source_decay_map", "subcycle_no_resolution"),
    ("toy_column_imex", "imex_default"),
    ("toy_column_imex", "stored"),
    ("toy_column_imex", "adjoint_imex"),
    ("toy_column_imex", "adjoint_split"),
    ("toy_solve_limit", "after"),
    ("toy_solve_limit", "before"),
    ("toy_resolve_decay", "resolve"),
    ("toy_resolve_decay", "subcycle"),
    ("toy_subcycle_limit", "after"),
    ("toy_subcycle_limit", "before"),
    ("toy_subcycle_limit", "scalar"),
    ("toy_subcycle_limit", "after_map"),
    ("toy_subcycle_groups", "limits"),
    ("toy_subcycle_groups", "faq"),
    ("toy_subcycle_groups", "tolerance"),
    ("toy_subcycle_groups", "tolerance_whole"),
    ("toy_scaled_decay", "leaf"),
    ("toy_scaled_decay", "leaf_cell"),
    ("toy_scaled_decay", "group_limits"),
    ("toy_scaled_decay", "group_tolerance"),
    ("toy_regime_switch", "hold"),
    ("toy_regime_switch", "nohold"),
    ("toy_regime_locate", "hold"),
    ("toy_regime_locate", "locate"),
    ("toy_freeze_relax", "frozen"),
    ("toy_freeze_relax", "unfrozen"),
    ("box_scaled", "scaled_ptc"),
    ("box_scaled", "recover_method"),
    ("bounded_own_columns", "split"),
    ("box_state_scale", "state_scale"),
    ("box_state_scale", "late_scale"),
    ("box_state_bound", "state_bound"),
    ("box_held_step", "held_step"),
    ("block_steps", "newton_global"),
    ("block_steps", "newton_block"),
    ("block_steps", "ptc_block"),
    ("salt_dip", "step_limit"),
    ("section_blocks", "newton_global"),
    ("section_blocks", "newton_block"),
    ("section_blocks", "ptc_block"),
    ("box_relax", "relax"),
    ("box_relax", "relax_accept"),
    ("box_relax_group", "grouped"),
    ("box_relax_group", "ungrouped"),
    ("box_relax_last", "last"),
    ("box_relax_last", "last_accept"),
    ("adjoint_cubic", "newton"),
    ("adjoint_box", "newton"),
    ("guess_start", "newton"),
    ("guess_start", "observed"),
    ("argument_bands", "faces"),
    ("argument_bands", "nofaces"),
    ("argument_behind_observed", "reach"),
    ("toy_phase_joint", "adjoint"),
    ("toy_robertson_dae", "kvaerno4_adjoint"),
    ("toy_robertson_dae", "trbdf2_adjoint"),
    ("toy_box_lcp", "newton_inexact"),
    ("toy_cubic_roots", "newton_inexact"),
    ("toy_column_imex", "rodas4"),
    ("toy_column_imex", "trbdf2"),
    ("toy_column_imex", "imex"),
    ("toy_source_decay_map", "map"),
    ("assembly_inline", "by-process"),
    ("assembly_inline", "frozen"),
    ("assembly_inline", "frozen_auto"),
    ("assembly_inline", "together_scaled"),
    ("assembly_inline", "together"),
    ("step_increment", "leaf"),
    ("step_increment", "remap"),
    ("operator_bind_dt", "leaf"),
    ("operator_bind_dt", "frozen"),
    ("operator_bind_dt", "subcycle"),
    ("operator_bind_dt", "coupled"),
    ("map_parameter", "lagged"),
    ("kept_observeds", "shared"),
    ("kept_observeds", "unshared"),
    ("handed_observeds", "handed"),
    ("handed_observeds", "unhanded"),
    ("handed_observeds", "switching"),
    ("handed_observeds", "last_pass"),
    ("kept_observeds", "derivatives"),
    ("kept_observeds", "build_time"),
    ("mapped_unknown", "solved"),
    ("mapped_unknown", "mapped"),
    ("no_operators", "auto"),
    ("no_operators", "empty"),
    ("no_states", "auto"),
    ("toy_source_decay_map", "limits"),
    ("toy_source_decay_map", "subcycle"),
    ("picard_pairing", "picard"),
    ("picard_pairing", "newton"),
    ("toy_column_staggered", "trbdf2"),
    ("toy_column_staggered", "rodas4"),
    ("held_inputs", "split"),
    ("held_inputs", "frozen"),
    ("held_inputs", "together"),
    ("held_inputs", "split_linearized"),
    ("held_inputs", "together_linearized"),
    ("held_switching_start", "rodas4"),
    ("held_switching_start", "tsit5"),
    ("held_lifted_observed", "split"),
    ("toy_column_staggered", "linearized"),
    ("cell_block_leaf", "linearized"),
    ("cell_block_leaf", "linearized_dense"),
    ("cell_block_leaf", "rodas4"),
    ("cell_block_leaf", "rodas4_dense"),
    ("cell_block_leaf", "trbdf2_nopivot"),
    ("cell_block_leaf", "trbdf2_dense"),
    ("cell_block_wide", "rodas4"),
    ("cell_block_wide", "rodas4_dense"),
    ("toy_column_mixed", "mixed"),
    ("toy_column_mixed", "linearized"),
    ("toy_column_mixed", "bordered"),
    ("toy_column_mixed", "auto"),
    ("toy_column_mixed", "single"),
    ("zero_side", "tsit5"),
    ("zero_side", "forward_euler"),
];

/// The left-hand-side `op` of every equation of a model and its subsystems.
fn lhs_ops(model: &Value, out: &mut Vec<String>) {
    for eq in model["equations"].as_array().into_iter().flatten() {
        out.push(eq["lhs"]["op"].as_str().unwrap_or_default().to_string());
    }
    for sub in model["subsystems"].as_object().into_iter().flatten() {
        lhs_ops(sub.1, out);
    }
}

/// The numbers of `const` values in `v` written as integral floats, which
/// §2.2's canonical number form writes as integers wherever the `const`
/// node came from.
fn integral_float_consts(v: &Value, out: &mut Vec<String>) {
    fn numbers(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Number(n) if n.is_f64() && n.as_f64().unwrap().fract() == 0.0 => {
                out.push(n.to_string())
            }
            Value::Array(a) => a.iter().for_each(|x| numbers(x, out)),
            _ => {}
        }
    }
    match v {
        Value::Object(m) => {
            if m.get("op").and_then(Value::as_str) == Some("const") {
                if let Some(x) = m.get("value") {
                    numbers(x, out);
                }
            }
            m.values().for_each(|x| integral_float_consts(x, out));
        }
        Value::Array(a) => a.iter().for_each(|x| integral_float_consts(x, out)),
        _ => {}
    }
}

/// `v` serialized with every object's keys sorted: EarthSciAST holds some
/// maps (a `faq` node's `ranges`) as hash maps, whose order varies.
fn canonical(mut v: Value) -> String {
    v.sort_all_objects();
    v.to_string()
}

/// `v` with every object's keys in reverse order.
fn reversed_keys(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.iter()
                .rev()
                .map(|(k, x)| (k.clone(), reversed_keys(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(reversed_keys).collect()),
        x => x.clone(),
    }
}

fn run_config(fixture: &str, case: &str) -> PathBuf {
    conformance()
        .join("plans/fixtures")
        .join(fixture)
        .join(format!("{case}.run.json"))
}

#[test]
fn ic_reads_follow_all_indexed_definitions() {
    let path = conformance().join("plans/fixtures/initial_state/indexed.esm");
    let file = earthsci_ast::load_path(&path).unwrap();
    let flat = earthsci_ast::flatten(&file).unwrap();
    assert!(earthsci_integrator_planner::model::ic_reads(&flat).contains("Store.s"));
}

/// The planner's `u_0` (spec/plan.md §4): the initial state the first
/// operator's right-hand-side document builds.
fn initial_state(p: &Planned, dofs: &Dofs) -> Vec<f64> {
    let (_, docs) = p.documents.iter().next().unwrap();
    let rhs: Value = serde_json::from_slice(&docs.rhs).unwrap();
    numeric::Program::with_initial_state(&p.model, &rhs, (p.interval.start, p.interval.end), dofs)
        .unwrap()
        .1
}

fn planned(fixture: &str, case: &str) -> Planned {
    planned_with(fixture, case, Validate::Structural)
}

fn planned_with(fixture: &str, case: &str, validate: Validate) -> Planned {
    let options = Options {
        validate,
        ..Options::default()
    };
    plan(&run_config(fixture, case), &options, &AstDiffBands)
        .unwrap_or_else(|e| panic!("{fixture}/{case}: {e}"))
}

#[test]
fn rosenbrock_stages_exclude_linearized_steps() {
    let ros = planned("forcing_box", "rosenbrock");
    assert!(ros.rosenbrock_stages().contains_key("a"));
    assert_eq!(ros.rosenbrock_stages(), ros.second_order_stages());

    let be = planned("forcing_box", "backward_euler_linearized");
    assert!(be.rosenbrock_stages().is_empty());
    assert_eq!(be.second_order_stages()["a"], 1);
}

/// spec/plan.md §6.6: the operators whose Jacobian no reverse step forms, and
/// no other, get a state product, and only with `adjoint`.
#[test]
fn state_products_follow_the_method() {
    for (fixture, case, want) in [
        ("forcing_box", "tsit5", &["a", "b", "c"][..]),
        ("forcing_box", "rosenbrock", &[]),
        ("forcing_box", "backward_euler_linearized", &[]),
        ("forcing_box", "imex_linearized", &["c"]),
        ("toy_column_imex", "imex", &[]),
        ("toy_column_imex", "adjoint_imex", &["horizontal"]),
        (
            "toy_column_imex",
            "adjoint_split",
            &["chemistry", "horizontal"],
        ),
        ("toy_robertson_dae", "kvaerno4_adjoint", &[]),
        ("adjoint_cubic", "newton", &[]),
    ] {
        let plan = planned(fixture, case).plan_json();
        let with: Vec<&str> = (plan["operators"].as_object().unwrap().iter())
            .filter(|(_, e)| e.get("vjp_u").is_some())
            .map(|(o, _)| o.as_str())
            .collect();
        assert_eq!(with, want, "{fixture}/{case}");
    }
}

fn plan_observed_shape_variant(
    fixture: &str,
    case: &str,
    edit: impl FnOnce(&mut Value, &mut Value),
) -> Result<Planned, PlanError> {
    let config_path = run_config(fixture, case);
    let read = |path| serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap();
    let mut config = read(config_path.clone());
    let mut model = read(
        config_path
            .parent()
            .unwrap()
            .join(config["model"].as_str().unwrap()),
    );
    edit(&mut model, &mut config);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("observed_shape_variants")
        .join(fixture);
    std::fs::create_dir_all(&dir).unwrap();
    config["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    plan(&path, &Options::default(), &AstDiffBands)
}

#[test]
fn behind_probe_falls_back_to_full_reach() {
    let p = plan_observed_shape_variant("argument_behind_observed", "reach", |model, _| {
        model["models"]["Col"]["equations"][0]["rhs"] = json!({
            "op": "faq", "args": [], "output_idx": ["i", "k"],
            "ranges": {"i": [1, 3], "k": [1, 4], "j": [1, 3], "l": [1, 5]},
            "reduce": "max", "expr": {"op": "index", "args": ["P", "j", "l"]}
        });
    })
    .unwrap();
    assert_eq!(p.operator_json("opc")["locality"]["class"], "global");
    assert_eq!(p.operator_json("opd")["locality"]["class"], "column");
}

#[test]
fn held_and_mapped_broadcast_observed_uses_named_axes() {
    let p = plan_observed_shape_variant("held_lifted_observed", "split", |model, config| {
        let eq = model["models"]["Mtc"]["equations"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|eq| eq["lhs"] == "kg")
            .unwrap();
        eq["rhs"]["op"] = json!("broadcast");
        eq["rhs"]["fn"] = json!("*");
        config["operators"]["map_kg"] = json!({"map": {"Host.a": "Mtc.kg"}});
        config["schedule"]["sequence"]
            .as_array_mut()
            .unwrap()
            .push(json!({"map": "map_kg"}));
    })
    .unwrap();
    let files = p.files().unwrap();
    let read = |path| serde_json::from_slice::<Value>(&files[path]).unwrap();
    let rhs = read("derived/transfer.rhs.esm");
    let held = read("derived/transfer.held.esm");
    let mapped = read("derived/map_kg.map.esm");
    assert_eq!(
        rhs["models"]["Mtc"]["variables"]["kg"]["shape"],
        json!(["x", "y"])
    );
    for doc in [held, mapped] {
        assert_eq!(
            doc["models"]["FrozenEval"]["variables"]["frozen_1"]["shape"],
            json!(["x", "y"])
        );
    }
}

#[test]
fn l1_by_uses_inferred_axes_of_the_frozen_observed() {
    let p = plan_observed_shape_variant("toy_picard_roots", "l1_by_face", |model, _| {
        model["models"]["Picard"]["variables"]["nu"]
            .as_object_mut()
            .unwrap()
            .remove("shape");
    })
    .unwrap();
    assert_eq!(
        p.plan_json()["schedule"]["method"]["converged"]["norm"],
        json!({"l1_by": "face", "stride": 2, "count": 2})
    );
}

#[test]
fn relax_rejects_an_inferred_shape_that_differs_from_the_unknown() {
    let result = plan_observed_shape_variant("box_relax_group", "grouped", |model, config| {
        let salt = &mut model["models"]["Salt"];
        salt["variables"]["cell_measure"] = json!({"type": "unknown"});
        salt["equations"].as_array_mut().unwrap().push(json!({
            "lhs": "cell_measure",
            "rhs": {
                "op": "faq", "args": [], "output_idx": ["i"],
                "ranges": {"i": {"from": "cell"}}, "expr": 1.0
            }
        }));
        config["schedule"]["method"]["relax"]["measure"]["Salt.E"] = json!("Salt.cell_measure");
    });
    let Err(PlanError::Refused(refusal)) = result else {
        panic!("expected a shape refusal");
    };
    assert_eq!(refusal.code, "solve_relax_invalid");
    assert_eq!(refusal.pointer, "/schedule/method/relax/measure/Salt.E");
}

/// `last_pass` (D221): its observed joins the frozen observeds after the
/// relax parts; a target that is not a state, one that is the node's
/// unknown, and an observed of another shape are refused.
#[test]
fn relax_last_pass() {
    let p = plan_observed_shape_variant("box_relax_last", "last", |_, _| {}).unwrap();
    assert_eq!(
        p.plan_json()["operators"]["salt"]["frozen"],
        json!(["Salt.L", "Salt.phi", "Salt.small", "Salt.full"])
    );
    let p = plan_observed_shape_variant("box_relax_last", "last", |_, config| {
        config["schedule"]["method"]["relax"]["last_pass"] = json!({"Salt.W": "Salt.S"});
    })
    .unwrap();
    assert_eq!(
        p.plan_json()["operators"]["salt"]["frozen"],
        json!(["Salt.L", "Salt.phi", "Salt.small", "Salt.full", "Salt.S"])
    );
    let p = plan_observed_shape_variant("box_relax_last", "last", |_, config| {
        let mut first = config["schedule"].clone();
        first["method"]["relax"]["last_pass"]["Salt.W"] = json!("Salt.S");
        let mut second = first.clone();
        second["method"]["relax"]["last_pass"]["Salt.W"] = json!("Salt.g");
        config["schedule"] = json!({"sequence": [first, second]});
    })
    .unwrap();
    assert_eq!(
        p.plan_json()["operators"]["salt"]["frozen"],
        json!([
            "Salt.L",
            "Salt.phi",
            "Salt.small",
            "Salt.full",
            "Salt.S",
            "Salt.g"
        ])
    );
    let refused = |key: &str, value: &str, model_change: bool| {
        let result = plan_observed_shape_variant("box_relax_last", "last", |model, config| {
            if model_change {
                let salt = &mut model["models"]["Salt"];
                salt["variables"]["one"] = json!({"type": "unknown"});
                salt["equations"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"lhs": "one", "rhs": 1.0}));
            }
            config["schedule"]["method"]["relax"]["last_pass"] = json!({key: value});
        });
        let Err(PlanError::Refused(refusal)) = result else {
            panic!("expected a refusal for last_pass {key}: {value}");
        };
        (refusal.code, refusal.pointer)
    };
    assert_eq!(
        refused("Salt.K", "Salt.L", false),
        (
            "name_wrong_kind",
            "/schedule/method/relax/last_pass/Salt.K".into()
        )
    );
    assert_eq!(
        refused("Salt.E", "Salt.L", false),
        (
            "name_wrong_kind",
            "/schedule/method/relax/last_pass/Salt.E".into()
        )
    );
    assert_eq!(
        refused("Salt.W", "Salt.T", false),
        (
            "name_wrong_kind",
            "/schedule/method/relax/last_pass/Salt.W".into()
        )
    );
    assert_eq!(
        refused("Salt.W", "Salt.one", true),
        (
            "solve_relax_invalid",
            "/schedule/method/relax/last_pass/Salt.W".into()
        )
    );
}

fn canon(v: &Value) -> String {
    jcs::to_string(v).unwrap()
}

fn same(got: &Value, want: &Value, what: &str) {
    assert_eq!(canon(got), canon(want), "{what}");
}

const F64S: &str =
    r#"{"factors": "f64", "jacobian": "f64", "rhs": "f64", "state": "f64", "tables": "f64"}"#;

fn f64s() -> Value {
    serde_json::from_str(F64S).unwrap()
}

/// `validation` for operators `ops` (already in code-point order): the
/// structural checks only, whatever `validate` is (D188).
fn validation(ops: &[&str]) -> Value {
    let mut v = vec![json!({"check": "rhs_sum", "passed": true})];
    for op in ops {
        v.push(json!({"check": "non_empty", "operator": op, "passed": true}));
    }
    Value::Array(v)
}

fn locality_classes(p: &Planned) -> Vec<(String, usize, usize, String, &'static str)> {
    p.terms
        .iter()
        .zip(&p.term_localities)
        .map(|(t, l)| {
            (
                t.variable.clone(),
                t.contribution,
                t.summand,
                t.provenance.clone(),
                l.class.as_str(),
            )
        })
        .collect()
}

fn band_pairs(o: &Value) -> Vec<(String, String)> {
    o["structure"]["bands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            (
                b["row"].as_str().unwrap().to_string(),
                b["col"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

/// Resolves the schemas' `$ref`s to `spec/schemas/<file>` by file name.
struct SpecSchemas;

impl jsonschema::Retrieve for SpecSchemas {
    fn retrieve(
        &self,
        uri: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        let name = uri.path().as_str().rsplit('/').next().unwrap_or_default();
        let path = conformance().join("../../spec/schemas").join(name);
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

fn plan_schema() -> jsonschema::Validator {
    let path = conformance().join("../../spec/schemas/plan.schema.json");
    let schema: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    jsonschema::draft202012::options()
        .with_retriever(SpecSchemas)
        .build(&schema)
        .unwrap()
}

/// `CASES` is every `<case>.run.json` under the fixtures, so `every_case`,
/// which requires each case's golden, cannot skip one.
#[test]
fn every_case_is_listed() {
    let root = conformance().join("plans/fixtures");
    let mut found: Vec<(String, String)> = Vec::new();
    for fixture in std::fs::read_dir(&root).unwrap() {
        let fixture = fixture.unwrap();
        if !fixture.file_type().unwrap().is_dir() {
            continue;
        }
        let name = fixture.file_name().to_string_lossy().into_owned();
        for f in std::fs::read_dir(fixture.path()).unwrap() {
            let f = f.unwrap().file_name().to_string_lossy().into_owned();
            if let Some(case) = f.strip_suffix(".run.json") {
                found.push((name.clone(), case.to_string()));
            }
        }
    }
    found.sort();
    let mut listed: Vec<(String, String)> = CASES
        .iter()
        .map(|(f, c)| (f.to_string(), c.to_string()))
        .collect();
    listed.sort();
    assert_eq!(found, listed, "CASES must list every fixture case");
}

/// Every case plans, passing the numerical check of its bands under
/// `validate: "full"` (D188); its plan validates; its derived documents load
/// and flatten with EarthSciAST; and the plan equals its golden.
#[test]
fn every_case() {
    let schema = plan_schema();
    for (fixture, case) in CASES {
        let p = planned_with(fixture, case, Validate::Full);
        let plan_json = p.plan_json();
        let errors: Vec<String> = schema
            .iter_errors(&plan_json)
            .map(|e| format!("{e} at {}", e.instance_path()))
            .collect();
        assert!(errors.is_empty(), "{fixture}/{case}: {errors:?}");
        // The written bytes are canonical.
        let bytes = p.plan_bytes().unwrap();
        assert_eq!(String::from_utf8(bytes.clone()).unwrap(), canon(&plan_json));
        // Each derived document loads and flattens, and the Jacobian
        // document has one band field per band and no `ic` equation.
        for (op, d) in &p.documents {
            // An operator run only frozen has no Jacobian document (D151).
            let Some(jacobian) = d.jacobian.as_ref() else {
                continue;
            };
            let jac_json: Value = serde_json::from_slice(jacobian).unwrap();
            // §2.2: every `const` value of both documents in the canonical
            // number form.
            for (kind, bytes) in [("rhs", &d.rhs), ("jacobian", jacobian)] {
                let mut bad = Vec::new();
                integral_float_consts(&serde_json::from_slice(bytes).unwrap(), &mut bad);
                assert!(
                    bad.is_empty(),
                    "{fixture}/{case} {op}.{kind}: const values {bad:?} written as integral floats"
                );
            }
            let mut ops = Vec::new();
            for m in jac_json["models"].as_object().unwrap().values() {
                lhs_ops(m, &mut ops);
            }
            assert!(
                !ops.is_empty(),
                "{fixture}/{case} {op}.jacobian has no equation"
            );
            assert!(
                !ops.contains(&"ic".to_string()),
                "{fixture}/{case} {op}.jacobian has an ic equation"
            );
            let rhs = FlatView::new(std::str::from_utf8(&d.rhs).unwrap())
                .unwrap_or_else(|e| panic!("{fixture}/{case} {op}.rhs: {e}"));
            let jac = FlatView::new(std::str::from_utf8(jacobian).unwrap())
                .unwrap_or_else(|e| panic!("{fixture}/{case} {op}.jacobian: {e}"));
            // The planner loads a document from its wire form in memory, not
            // from its bytes (`FlatView::of_document`): the same document
            // with its keys in another order loads and flattens as the
            // bytes do.
            for (kind, bytes, text) in [("rhs", &d.rhs, &rhs), ("jacobian", jacobian, &jac)] {
                let doc = reversed_keys(&serde_json::from_slice(bytes).unwrap());
                let mem = FlatView::of_document(doc)
                    .unwrap_or_else(|e| panic!("{fixture}/{case} {op}.{kind}: {e}"));
                assert_eq!(
                    canonical(serde_json::to_value(&mem.flat).unwrap()),
                    canonical(serde_json::to_value(&text.flat).unwrap()),
                    "{fixture}/{case} {op}.{kind}: loaded from memory"
                );
                assert_eq!(
                    canonical(serde_json::to_value(&mem.data_sources).unwrap()),
                    canonical(serde_json::to_value(&text.data_sources).unwrap()),
                    "{fixture}/{case} {op}.{kind}: data sources loaded from memory"
                );
            }
            let fields = jac
                .flat
                .state_variables
                .keys()
                .filter(|k| k.starts_with("JacobianEval.J_"))
                .count();
            // A split document (§6.2) has one band field per own-column band.
            let bands = match &p.structures[op].split_bands {
                Some(own) if d.jacobian_kind == "split_jacobian" => own.len(),
                _ => p.structures[op].bands.len(),
            };
            assert_eq!(fields, bands, "{fixture}/{case} {op}");
        }
        // A stencil operator's footprint reads the pattern its radius reads
        // (§5.2.2, §5.4): on each horizontal axis its offsets reach exactly
        // the radius, -lower to upper.
        for (op, st) in &p.structures {
            let Some(footprint) = &st.footprint else {
                continue;
            };
            let radius = &p.operators[op].locality.radius;
            for (i, h) in p.axes.horizontal.iter().enumerate() {
                let offs = footprint.iter().map(|v| v[i]);
                let reach = (-offs.clone().min().unwrap(), offs.max().unwrap());
                assert_eq!(Some(&reach), radius.get(h), "{fixture}/{case} {op} {h}");
            }
        }
        check_golden(fixture, case, &p, &bytes);
        check_warnings(fixture, case, &p);
    }
}

/// The report's `warnings` (§5.2.1), the same in every planner: those of
/// `<case>.expected-warnings.json`, or none without one.
fn check_warnings(fixture: &str, case: &str, p: &Planned) {
    let path = conformance()
        .join("plans/fixtures")
        .join(fixture)
        .join(format!("{case}.expected-warnings.json"));
    let want: Value = match std::fs::read(&path) {
        Ok(text) => serde_json::from_slice(&text).unwrap(),
        Err(_) => json!([]),
    };
    same(
        &p.report["warnings"],
        &want,
        &format!("{fixture}/{case}: plan.report.json warnings"),
    );
}

/// The case's golden, written by the Julia planner (§9); a missing golden is
/// a harness error.
fn check_golden(fixture: &str, case: &str, p: &Planned, plan_bytes: &[u8]) {
    let golden = conformance()
        .join("plans/fixtures")
        .join(fixture)
        .join(format!("{case}.golden"));
    let want = std::fs::read(golden.join("plan.json")).unwrap_or_else(|e| {
        panic!(
            "harness error: {fixture}/{case} has no golden plan.json at {} \
             (write it with tools/plan-goldens.jl): {e}",
            golden.display()
        )
    });
    assert!(
        want == plan_bytes,
        "{fixture}/{case}: plan.json differs from the golden"
    );
    let derived = golden.join("derived");
    let mut files: Vec<String> = std::fs::read_dir(&derived)
        .unwrap_or_else(|e| {
            panic!(
                "harness error: {fixture}/{case}: the golden has no {}: {e}",
                derived.display()
            )
        })
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    let mut ours: Vec<String> = Vec::new();
    for (op, d) in &p.documents {
        for (kind, bytes) in d.kinds() {
            let name = format!("{op}.{kind}.esm");
            let want = std::fs::read(golden.join("derived").join(&name))
                .unwrap_or_else(|e| panic!("{fixture}/{case}: golden derived/{name}: {e}"));
            assert!(
                &want == bytes,
                "{fixture}/{case}: derived/{name} differs from the golden"
            );
            ours.push(name);
        }
    }
    // The map and limit documents (§6.8, D132).
    for (path, _, _, bytes) in &p.observed_docs {
        let name = path.trim_start_matches("derived/").to_string();
        let want = std::fs::read(golden.join("derived").join(&name))
            .unwrap_or_else(|e| panic!("{fixture}/{case}: golden derived/{name}: {e}"));
        assert!(
            &want == bytes,
            "{fixture}/{case}: derived/{name} differs from the golden"
        );
        ours.push(name);
    }
    ours.sort();
    assert_eq!(files, ours, "{fixture}/{case}: derived documents");
    // The band values: a missing file is a harness error (§8.2). An
    // operator run only frozen has no Jacobian, so no file (D151).
    for op in p.operators.keys() {
        let path = golden
            .join("validation")
            .join(format!("{op}.bandvalues.json"));
        if p.documents.get(op).is_some_and(|d| d.jacobian.is_none()) {
            assert!(
                !path.exists(),
                "{fixture}/{case}: {op} runs only frozen, and the golden has its band values"
            );
            continue;
        }
        let text = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "harness error: {fixture}/{case}: the golden has no {}: {e}",
                path.display()
            )
        });
        let file: Value = serde_json::from_slice(&text).unwrap();
        compare_band_values(p, op, &file)
            .unwrap_or_else(|e| panic!("{fixture}/{case} {op} band values: {e}"));
    }
}

/// The comparison of §8.2 on files written from Rust's own values: equal
/// values pass, a changed value or a missing entry fails.
#[test]
fn band_value_comparison() {
    for (fixture, case) in [
        ("pointwise_chemistry", "auto"),
        ("periodic_stencil", "auto"),
    ] {
        let p = planned(fixture, case);
        let dofs = Dofs::new(&p.model);
        let u0 = initial_state(&p, &dofs);
        let states =
            numeric::sampled_states(&p.model, &u0, p.interval.start, p.interval.end).unwrap();
        let op = p.operators.keys().next().unwrap().clone();
        let file = band_values_file(&p, &op, &states);
        compare_band_values(&p, &op, &file).unwrap();
        let mut changed = file.clone();
        let v = changed["samples"][1]["entries"][0][2].as_f64().unwrap();
        changed["samples"][1]["entries"][0][2] = json!(v * (1.0 + 1e-6) + 1e-12);
        assert!(compare_band_values(&p, &op, &changed).is_err());
        let mut missing = file.clone();
        missing["samples"][0]["entries"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(compare_band_values(&p, &op, &missing).is_err());
        // The file's own form: a duplicate entry, a dropped or empty sample
        // list, a shifted t, and a u without every DOF all fail.
        let mut twice = file.clone();
        let first = twice["samples"][0]["entries"][0].clone();
        twice["samples"][0]["entries"]
            .as_array_mut()
            .unwrap()
            .push(first);
        assert!(compare_band_values(&p, &op, &twice).is_err());
        let mut fewer = file.clone();
        fewer["samples"].as_array_mut().unwrap().pop();
        assert!(compare_band_values(&p, &op, &fewer).is_err());
        assert!(compare_band_values(&p, &op, &json!({"samples": []})).is_err());
        let mut shifted = file.clone();
        let t = shifted["samples"][0]["t"].as_f64().unwrap();
        shifted["samples"][0]["t"] = json!(t + 1.0);
        assert!(compare_band_values(&p, &op, &shifted).is_err());
        let mut short = file.clone();
        let name = p.dofs().element_names()[0].clone();
        short["samples"][2]["u"]
            .as_object_mut()
            .unwrap()
            .remove(&name);
        assert!(compare_band_values(&p, &op, &short).is_err());
    }
}

/// `band_model` (§8.2, Rust) passes the planner's own bands and catches a
/// wrong band value and a band missing from the pattern.
#[test]
fn band_model_catches_errors() {
    for (fixture, case) in [
        ("pointwise_chemistry", "auto"),
        ("column_contraction", "auto"),
    ] {
        let p = planned(fixture, case);
        let (op, docs) = p.documents.iter().next().unwrap();
        let tspan = (p.interval.start, p.interval.end);
        let rhs: Value = serde_json::from_slice(&docs.rhs).unwrap();
        let jac: Value = serde_json::from_slice(docs.jacobian.as_ref().unwrap()).unwrap();
        let dofs = Dofs::new(&p.model);
        let f = numeric::Program::new(&rhs, tspan, &dofs).unwrap();
        let jp = numeric::Program::new(&jac, tspan, &dofs).unwrap();
        let names = dofs.element_names();
        let u0 = initial_state(&p, &dofs);
        let base = numeric::sampling_base(&u0);
        let s = &numeric::samples(&u0, tspan.0, tspan.1)[1];
        let (bands, ops) = (&p.structures[op].bands, &p.structures[op].operators);
        let jb =
            numeric::band_jacobian(&jp, &dofs, bands, ops, &s.u, s.t, &s.forcing, &[]).unwrap();
        let pattern = numeric::pattern(&dofs, bands, ops).unwrap();
        let rows = vec![true; dofs.n];
        let check = |jb: &numeric::Sparse, pattern: &numeric::Sparse| {
            let at = validation::At {
                dofs: &dofs,
                sample: s,
                base: &base,
                names: &names,
                scale: None,
            };
            validation::band_model(&f, &at, jb, pattern, &rows, &[])
        };
        check(&jb, &pattern).unwrap();
        // A wrong value.
        let mut wrong = jb.clone();
        let (k, v) = wrong.iter().next().map(|(k, v)| (*k, *v)).unwrap();
        wrong.insert(k, v * 1.01 + 1e-3);
        assert!(check(&wrong, &pattern).is_err(), "{fixture}: wrong value");
        // An off-diagonal entry missing from the bands and the pattern.
        let (k, _) = jb.iter().find(|((r, c), v)| r != c && **v != 0.0).unwrap();
        let (mut jb2, mut pattern2) = (jb.clone(), pattern.clone());
        jb2.remove(k);
        pattern2.remove(k);
        assert!(check(&jb2, &pattern2).is_err(), "{fixture}: missing band");
    }
}

/// The colouring of §8.2 on the fixtures: the number of colours and
/// Σ c·colour(c) (c 0-based), the numbers the Julia planner's tests fix,
/// and no row with two pattern columns of one colour.
#[test]
fn colourings_match_julia() {
    let want: &[(&str, &str, &str, usize, usize)] = &[
        ("pointwise_chemistry", "auto", "default_pointwise", 3, 98),
        ("periodic_stencil", "auto", "default_stencil", 8, 1904),
        ("column_contraction", "auto", "default_column", 5, 1230),
        ("reseact_shaped", "named", "chemistry", 3, 59760),
        ("reseact_shaped", "named", "mixing", 4, 70632),
        ("reseact_shaped", "named", "transport", 9, 147168),
        ("toy_robertson", "rodas4", "kinetics", 3, 5),
    ];
    for (fixture, case, op, colours, sig) in want {
        let p = planned(fixture, case);
        let dofs = Dofs::new(&p.model);
        let st = &p.structures[*op];
        let pattern = numeric::pattern(&dofs, &st.bands, &st.operators).unwrap();
        let colour = validation::colour_columns(dofs.n, &pattern);
        assert_eq!(colour, validation::colour_columns(dofs.n, &pattern));
        let got = (
            colour.iter().max().map_or(0, |m| m + 1),
            colour.iter().enumerate().map(|(c, k)| c * k).sum::<usize>(),
        );
        assert_eq!(got, (*colours, *sig), "{fixture}/{case} {op}");
        let mut seen = std::collections::BTreeSet::new();
        for (r, c) in pattern.keys() {
            assert!(
                seen.insert((*r, colour[*c])),
                "{fixture}/{case} {op}: row {r} has two columns of colour {}",
                colour[*c]
            );
        }
    }
}

/// `rhs_sum` (§8.1) passes the planner's documents and refuses a broken
/// split: a term dropped, a sign flipped, a term doubled, a parameter's
/// default, an observed's definition or an initial condition changed in
/// one operator's document.
#[test]
fn rhs_sum_catches_broken_splits() {
    use earthsci_integrator_planner::sumcheck;
    fn walk_eqs(c: &mut Value, f: &mut dyn FnMut(&mut Value) -> bool) -> bool {
        for eq in c["equations"].as_array_mut().unwrap() {
            if f(eq) {
                return true;
            }
        }
        if let Some(subs) = c.get_mut("subsystems").and_then(Value::as_object_mut) {
            for s in subs.values_mut() {
                if walk_eqs(s, f) {
                    return true;
                }
            }
        }
        false
    }
    fn is_d(eq: &Value) -> bool {
        eq["lhs"]["op"] == "D"
    }
    fn nonzero(eq: &Value) -> bool {
        let zero = eq["rhs"]["op"] == "makearray" && eq["rhs"]["values"] == json!([0.0]);
        !(eq["rhs"].is_number() || zero)
    }
    // Applies `f` to the first equation of the first operator's document
    // it accepts, and runs `rhs_sum` on the documents with that one edited.
    fn broken(p: &Planned, mut f: impl FnMut(&mut Value) -> bool) -> Option<Result<usize, String>> {
        let docs: Vec<(String, Value)> = p
            .documents
            .iter()
            .map(|(o, d)| (o.clone(), serde_json::from_slice(&d.rhs).unwrap()))
            .collect();
        for (k, (_, doc)) in docs.iter().enumerate() {
            let mut doc = doc.clone();
            let edited = doc["models"]
                .as_object_mut()
                .unwrap()
                .values_mut()
                .any(|c| walk_eqs(c, &mut f));
            if !edited {
                continue;
            }
            let views: Vec<FlatView> = docs
                .iter()
                .enumerate()
                .map(|(j, (_, d))| {
                    FlatView::of_document(if j == k { doc.clone() } else { d.clone() }).unwrap()
                })
                .collect();
            let refs: Vec<(&str, &earthsci_ast::FlattenedSystem)> = docs
                .iter()
                .zip(&views)
                .map(|((o, _), v)| (o.as_str(), &v.flat))
                .collect();
            return Some(sumcheck::rhs_sum(&p.model, &refs, &p.held));
        }
        None
    }
    fn rhs_of(eq: &mut Value) -> &mut Value {
        if eq["rhs"]["op"] == "faq" {
            &mut eq["rhs"]["expr"]
        } else {
            &mut eq["rhs"]
        }
    }
    for (fixture, case) in [
        ("reseact_shaped", "named"),
        ("forced_column", "named"),
        ("toy_advection_reaction", "strang"),
    ] {
        let p = planned(fixture, case);
        assert!(broken(&p, |_| true).is_some());
        let views: Vec<(String, FlatView)> = p
            .documents
            .iter()
            .map(|(o, d)| {
                (
                    o.clone(),
                    FlatView::new(std::str::from_utf8(&d.rhs).unwrap()).unwrap(),
                )
            })
            .collect();
        let refs: Vec<(&str, &earthsci_ast::FlattenedSystem)> =
            views.iter().map(|(o, v)| (o.as_str(), &v.flat)).collect();
        assert!(
            sumcheck::rhs_sum(&p.model, &refs, &p.held).unwrap() > 0,
            "{fixture}/{case}"
        );
        // A term dropped: a fold's last summand removed.
        let r = broken(&p, |eq| {
            if !is_d(eq) {
                return false;
            }
            let body = rhs_of(eq);
            if body["op"] != "+" {
                return false;
            }
            *body = body["args"][0].clone();
            true
        });
        // (forced_column's operators hold one term per equation.)
        match r {
            None => assert_eq!(fixture, "forced_column"),
            Some(r) => assert!(r.is_err(), "{fixture}/{case}: a term dropped"),
        }
        // A sign flipped; a term doubled.
        for wrap in [
            (|r: Value| json!({"op": "-", "args": [r]})) as fn(Value) -> Value,
            |r: Value| json!({"op": "+", "args": [r.clone(), r]}),
        ] {
            let r = broken(&p, |eq| {
                if !is_d(eq) || !nonzero(eq) {
                    return false;
                }
                let body = rhs_of(eq);
                *body = wrap(body.clone());
                true
            });
            assert!(
                matches!(r, Some(Err(_))),
                "{fixture}/{case}: a sign or a double"
            );
        }
        // A parameter's default changed: an edit of the declarations.
        let docs: Vec<(String, Value)> = p
            .documents
            .iter()
            .map(|(o, d)| (o.clone(), serde_json::from_slice(&d.rhs).unwrap()))
            .collect();
        let mut doc = docs[0].1.clone();
        let mut changed = false;
        for c in doc["models"].as_object_mut().unwrap().values_mut() {
            for v in c["variables"].as_object_mut().unwrap().values_mut() {
                if !changed && v["type"] == "parameter" && v["default"].is_number() {
                    v["default"] = json!(2.0 * v["default"].as_f64().unwrap() + 1.0);
                    changed = true;
                }
            }
        }
        assert!(changed, "{fixture}/{case}");
        let views: Vec<FlatView> = docs
            .iter()
            .enumerate()
            .map(|(j, (_, d))| {
                FlatView::of_document(if j == 0 { doc.clone() } else { d.clone() }).unwrap()
            })
            .collect();
        let refs: Vec<(&str, &earthsci_ast::FlattenedSystem)> = docs
            .iter()
            .zip(&views)
            .map(|((o, _), v)| (o.as_str(), &v.flat))
            .collect();
        assert!(
            sumcheck::rhs_sum(&p.model, &refs, &p.held).is_err(),
            "{fixture}/{case}: a default"
        );
    }
    // An observed defined otherwise than in the model, and an initial
    // condition changed (forced_column has both).
    let p = planned("forced_column", "named");
    let twice = |r: &Value| json!({"op": "*", "args": [2, r]});
    let r = broken(&p, |eq| {
        if !eq["lhs"].is_string() {
            return false;
        }
        eq["rhs"] = twice(&eq["rhs"]);
        true
    });
    assert!(matches!(r, Some(Err(_))), "an observed");
    let r = broken(&p, |eq| {
        if eq["lhs"]["op"] != "ic" {
            return false;
        }
        eq["rhs"] = twice(&eq["rhs"]);
        true
    });
    assert!(matches!(r, Some(Err(_))), "an initial condition");
    // An observed the document declares with its definition dropped.
    let docs: Vec<(String, Value)> = p
        .documents
        .iter()
        .map(|(o, d)| (o.clone(), serde_json::from_slice(&d.rhs).unwrap()))
        .collect();
    let k = docs
        .iter()
        .position(|(_, d)| d.to_string().contains("\"lhs\":\""))
        .expect("a document defining an observed");
    let mut views: Vec<FlatView> = docs
        .iter()
        .map(|(_, d)| FlatView::of_document(d.clone()).unwrap())
        .collect();
    // EarthSciAST's flatten refuses a document whose observed has no
    // equation (esm-spec §4.9.4), so the definition is dropped from the
    // flattened system, which is what the sum reads.
    let eqs = &mut views[k].flat.equations;
    let i = eqs
        .iter()
        .position(|e| matches!(e.lhs, earthsci_ast::Expr::Variable(_)))
        .expect("an observed's equation");
    eqs.remove(i);
    let refs: Vec<(&str, &earthsci_ast::FlattenedSystem)> = docs
        .iter()
        .zip(&views)
        .map(|((o, _), v)| (o.as_str(), &v.flat))
        .collect();
    let e = sumcheck::rhs_sum(&p.model, &refs, &p.held).unwrap_err();
    assert!(e.contains("without defining it"), "{e}");
}

/// The hand-written bands of stage 1 and EarthSciASTDiff's give every term
/// the same class.
#[test]
fn hand_bands_agree() {
    // The hand-written bands are written fixture by fixture and have none
    // for `forced_column`'s column contraction, so it is left out, and no
    // argument bands (D105), so `argument_bands` and
    // `argument_behind_observed` (D227) are too, and none for
    // `toy_column_imex`'s stencil seam (M4b, D131), and none for
    // `toy_column_staggered`'s and `toy_column_mixed`'s face sets (D153,
    // D191), none for `cell_block_leaf`'s and `cell_block_wide`'s sums
    // over bins (D179), none for `held_lifted_observed`'s sum over
    // sections (D187), none for `toy_subcycle_groups`'s exchange between
    // cells (D196), and none for `toy_regime_switch` (D209) or
    // `toy_regime_locate` (D212).
    for (fixture, case) in CASES.iter().filter(|(f, _)| {
        !matches!(
            *f,
            "forced_column"
                | "reseact_mini"
                | "argument_bands"
                | "argument_behind_observed"
                | "toy_column_imex"
                | "toy_column_staggered"
                | "toy_column_mixed"
                | "cell_block_leaf"
                | "cell_block_wide"
                | "held_lifted_observed"
                | "toy_subcycle_groups"
                | "toy_regime_switch"
                | "toy_regime_locate"
        )
    }) {
        let ours = planned(fixture, case);
        let hand = plan(&run_config(fixture, case), &Options::default(), &HandBands).unwrap();
        assert_eq!(
            locality_classes(&ours),
            locality_classes(&hand),
            "{fixture}/{case}"
        );
        for (name, op) in &ours.operators {
            assert_eq!(
                op.locality, hand.operators[name].locality,
                "{fixture}/{case} {name}"
            );
        }
    }
}

/// The probe document (§5.2.2) gives every term, band for band and in
/// order, the bands of its own right-hand-side document, and its probe
/// states carry their equation states' index sets and `ic` equations.
#[test]
fn probe_document_gives_each_terms_bands() {
    use earthsci_integrator_planner::astdiff::{self, testing, Mode};
    use earthsci_integrator_planner::{derived, model, runconfig, terms};
    for (fixture, case) in CASES {
        let rc = runconfig::read(&run_config(fixture, case)).unwrap();
        let mut info = model::read(&rc).unwrap();
        let ts = terms::terms(&info).unwrap();
        // As in `plan()` (§4.1): a document declares the used data-fed
        // parameters only, and one that an `ic` equation alone reads counts.
        info.set_used(ts.iter().map(|t| &t.names));
        // The probe itself succeeds: planning does not fall back.
        let probe = testing::probe(&info, &ts)
            .unwrap()
            .unwrap_or_else(|m| panic!("{fixture}/{case}: the probe document failed: {m}"));
        let each = testing::each_term(&info, &ts, Mode::Structure).unwrap();
        assert_eq!(probe, each, "{fixture}/{case}");
        // So do smaller batches (§5.2.2): with a lower bound, each batch is a
        // consecutive run within the bound in all, or a single term, and it
        // ends only where the next term would take it over the bound.
        let sizes: Vec<u64> = ts
            .iter()
            .map(|t| astdiff::operator_nodes(&t.expr, 1_000_000_000))
            .collect();
        let mut sorted = sizes.clone();
        sorted.sort_unstable();
        let median = sorted.get(sorted.len().saturating_sub(1) / 2).copied();
        let all: u64 = sizes.iter().sum();
        let mut bounds: Vec<u64> = [Some(0), Some(1), median, Some(all)]
            .into_iter()
            .flatten()
            .collect();
        bounds.dedup();
        for large in bounds {
            let batches = astdiff::probe_batches(&ts, large);
            let covered: Vec<usize> = batches.iter().flat_map(|r| r.clone()).collect();
            assert_eq!(
                covered,
                (0..ts.len()).collect::<Vec<_>>(),
                "{fixture}/{case}"
            );
            let total = |r: &std::ops::Range<usize>| sizes[r.clone()].iter().sum::<u64>();
            for r in &batches {
                assert!(
                    r.len() == 1 || total(r) <= large,
                    "{fixture}/{case} {large}: {batches:?} goes over the bound"
                );
            }
            for w in batches.windows(2) {
                assert!(
                    total(&w[0]) + sizes[w[1].start] > large,
                    "{fixture}/{case} {large}: {batches:?} ends early"
                );
            }
            assert_eq!(
                testing::in_batches(&info, &ts, large, Mode::Structure).unwrap(),
                each,
                "{fixture}/{case}: batches with large = {large}"
            );
        }
        let doc = derived::probe_document(&info, &ts);
        let probe_model = &doc["models"][derived::PROBE_COMPONENT];
        let vars = probe_model["variables"].as_object();
        assert_eq!(
            vars.map_or(0, |v| v.len()),
            ts.len(),
            "{fixture}/{case}: one probe state per term"
        );
        let eqs: Vec<&Value> = probe_model["equations"]
            .as_array()
            .into_iter()
            .flatten()
            .collect();
        for (k, t) in ts.iter().enumerate() {
            let x = derived::probe_state(k);
            let shape = &info.shapes[&t.variable];
            let want = if shape.is_empty() {
                Value::Null
            } else {
                json!(shape)
            };
            assert_eq!(
                vars.unwrap()[&format!("term_{}", k + 1)]["shape"],
                want,
                "{fixture}/{case} {k}"
            );
            let ics = |s: &str| {
                eqs.iter()
                    .filter(|e| e["lhs"]["op"] == "ic" && e["lhs"]["args"][0] == s)
                    .count()
            };
            let want = info
                .flat
                .field_ics
                .iter()
                .filter(|(s, _)| *s == t.variable)
                .count();
            assert_eq!(ics(&x), want, "{fixture}/{case} {k}: ic equations");
        }
    }
}

/// The number of `apply_operator` nodes in `x`.
fn nrefs(x: &Value) -> usize {
    match x {
        Value::Object(m) => {
            usize::from(m.get("op") == Some(&json!("apply_operator")))
                + m.values().map(nrefs).sum::<usize>()
        }
        Value::Array(a) => a.iter().map(nrefs).sum(),
        _ => 0,
    }
}

/// Derived documents keep operator references and carry their definitions
/// (spec/plan.md §4 step 5, §6.1.5). No EarthSciASTDiff here: these
/// documents are only written, loaded and flattened (the Julia planner's
/// test of the same name).
#[test]
fn derived_documents_keep_operator_references() {
    use earthsci_integrator_planner::{derived, model, runconfig, terms};
    for (fixture, case) in [("interp_slope", "named"), ("emission_compose", "named")] {
        let rc = runconfig::read(&run_config(fixture, case)).unwrap();
        let info = model::read(&rc).unwrap();
        assert_eq!(
            info.flat.template_registry.keys().collect::<Vec<_>>(),
            ["linear"],
            "{fixture}"
        );
        let ts = terms::terms(&info).unwrap();
        let want: usize = ts
            .iter()
            .map(|t| nrefs(&serde_json::to_value(&t.expr).unwrap()))
            .sum();
        assert!(want > 0, "{fixture}");
        let all: Vec<&terms::Term> = ts.iter().collect();
        for doc in [
            derived::rhs_document(&info, "all", &all),
            derived::probe_document(&info, &ts),
        ] {
            // Every reference is written as a reference, in the component
            // that holds it, which carries the one definition it reaches.
            assert_eq!(nrefs(&doc["models"]), want, "{fixture}");
            let with: Vec<&String> = doc["models"]
                .as_object()
                .unwrap()
                .iter()
                .filter(|(_, c)| c.get("operators").is_some())
                .map(|(k, _)| k)
                .collect();
            assert!(
                with == ["Chem"] || with == ["JacobianEval"],
                "{fixture}: {with:?}"
            );
            for c in doc["models"].as_object().unwrap().values() {
                let Some(ops) = c.get("operators") else {
                    continue;
                };
                assert_eq!(
                    ops.as_object().unwrap().keys().collect::<Vec<_>>(),
                    ["linear"]
                );
                assert_eq!(ops["linear"], info.flat.template_registry["linear"]);
            }
            // The document loads and flattens with its references kept,
            // against the same registry.
            let f = FlatView::of_document(doc).unwrap().flat;
            assert_eq!(
                f.template_registry.keys().collect::<Vec<_>>(),
                ["linear"],
                "{fixture}"
            );
            let kept: usize = f
                .equations
                .iter()
                .map(|eq| nrefs(&serde_json::to_value(&eq.rhs).unwrap()))
                .sum();
            assert_eq!(kept, want, "{fixture}");
        }
    }
}

#[test]
fn cross_component_term_by_label() {
    let p = planned("cross_component_term", "by-label");
    let path =
        conformance().join("plans/fixtures/cross_component_term/by-label.expected-plan.json");
    let text = std::fs::read_to_string(path).unwrap();
    let want: Value = serde_json::from_str(&text).unwrap();
    // The hand-written plan is in canonical form already.
    assert_eq!(canon(&want), text.trim_end_matches('\n'));
    let mut got = p.plan_json();
    for d in got["derived"].as_object_mut().unwrap().values_mut() {
        d["sha256"] = json!("0".repeat(64));
    }
    same(&got, &want, "plan.json");
}

#[test]
fn cross_component_term_by_readers() {
    // D162: the owner-less O3 sink reads Dep and Met, and `scavenging` lists both.
    let p = planned("cross_component_term", "by-readers");
    assert_eq!(p.operators["deposition"].writes, ["Chem.NO"]);
    assert_eq!(p.operators["scavenging"].writes, ["Chem.O3"]);
    assert_eq!(
        p.operators["scavenging"].reads,
        ["Chem.O3", "Dep.vd", "Met.h"]
    );
}

#[test]
fn cross_component_term_by_inline_readers() {
    let path = run_config("cross_component_term", "by-readers");
    let mut run: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(path.with_file_name("model.esm")).unwrap()).unwrap();
    // The denominator is retained as an observed, so Met is an indirect reader.
    run["inline"] = json!(["Join"]);
    model["models"]["Join"] = json!({
        "variables": {"hcopy": {"type": "unknown"}},
        "equations": [{"lhs": "hcopy", "rhs": "Met.h"}]
    });
    model["coupling"][0]["connector"]["equations"][0]["expression"]["args"][1] =
        json!("Join.hcopy");
    let p = earthsci_integrator_planner::plan_in_memory(
        "by-readers.run.json",
        &serde_json::to_vec(&run).unwrap(),
        &serde_json::to_vec(&model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    assert_eq!(p.operators["deposition"].writes, ["Chem.NO"]);
    assert_eq!(p.operators["scavenging"].writes, ["Chem.O3"]);
}

#[test]
fn cross_component_term_by_owner() {
    let p = planned("cross_component_term", "by-owner");
    let w = |n: &str| p.operators[n].writes.clone();
    let r = |n: &str| p.operators[n].reads.clone();
    assert_eq!(w("deposition"), ["Chem.NO"]);
    assert_eq!(r("deposition"), ["Chem.NO", "Dep.kNO"]);
    assert_eq!(w("scavenging"), ["Chem.O3"]);
    assert_eq!(r("scavenging"), ["Chem.O3", "Dep.vd", "Met.h"]);
    assert_eq!(p.operators["chemistry"].terms.len(), 3);
    for op in ["chemistry", "deposition", "scavenging"] {
        same(
            &p.operator_json(op)["stiffness"],
            &json!({"class": "stiff", "source": "run_config"}),
            op,
        );
    }
    for (op, var) in [("deposition", "Chem.NO"), ("scavenging", "Chem.O3")] {
        let o = p.operator_json(op);
        assert_eq!(band_pairs(&o), [(var.to_string(), var.to_string())]);
        same(
            &o["structure"]["block"],
            &json!({"vars": [var], "ordering": [1], "pattern": [[1, 1]], "lu_pattern": [[1, 1]]}),
            op,
        );
    }
    // The run config writes a one-child `sequence`, which §7.1 keeps, so the
    // leaf is `root.0` (expected.md).
    same(
        &p.resolved_schedule,
        &json!({"id": "root", "sequence": [{"alg": "Rodas4", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "jacobian": "symbolic", "leaf": ["chemistry", "deposition", "scavenging"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}]}),
        "schedule",
    );
    same(&p.partition["shards"], &json!({"root.0": 1}), "shards");
    same(
        &p.plan_json()["validation"],
        &validation(&["chemistry", "deposition", "scavenging"]),
        "validation",
    );
}

const CHEM: [&str; 3] = ["Chem.NO", "Chem.NO2", "Chem.O3"];

/// The nine (row, column) pairs of a 3 × 3 species block, as
/// EarthSciASTDiff orders them: equation order (NO2, NO, O3, as flattened),
/// then sorted column.
fn chem_pairs() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for r in ["Chem.NO2", "Chem.NO", "Chem.O3"] {
        for c in CHEM {
            out.push((r.to_string(), c.to_string()));
        }
    }
    out
}

fn full_block(vars: &[&str]) -> Value {
    let n = vars.len();
    let pairs: Vec<Value> = (1..=n)
        .flat_map(|i| (1..=n).map(move |j| json!([i, j])))
        .collect();
    json!({"vars": vars, "ordering": (1..=n).collect::<Vec<_>>(), "pattern": pairs, "lu_pattern": pairs})
}

/// `unnamed_lift/expected.md`: no index set is declared, so `flatten` names
/// the lift's dimension `_liftdim1_4` (spec/plan.md §6.1.3). It is the
/// lifted states' shape, the default axis, and in both derived documents'
/// `index_sets`; the band fields are shaped on it.
#[test]
fn unnamed_lift() {
    let set = "_liftdim1_4";
    let p = planned("unnamed_lift", "auto");
    let op = "default_pointwise";
    assert_eq!(p.operators.keys().collect::<Vec<_>>(), [op]);
    assert_eq!(p.model.states, ["Chem.NO", "Chem.NO2", "Chem.O3"]);
    for x in &p.model.states {
        assert_eq!(p.model.shapes[x], [set], "shape of {x}");
    }
    assert_eq!(p.axes.horizontal, [set]);
    assert_eq!(p.structures[op].class, "block_diagonal");
    let plan_json: Value = serde_json::from_slice(&p.plan_bytes().unwrap()).unwrap();
    assert_eq!(plan_json["partition"]["halo"], json!({set: 0}));
    let sets = json!({set: {"kind": "interval", "size": 4}});
    let d = &p.documents[op];
    let rhs: Value = serde_json::from_slice(&d.rhs).unwrap();
    let jac: Value = serde_json::from_slice(d.jacobian.as_ref().unwrap()).unwrap();
    for (name, doc) in [("rhs", &rhs), ("jacobian", &jac)] {
        assert_eq!(doc["index_sets"], sets, "{name} index_sets");
        assert!(doc.get("domain").is_none(), "{name} has a domain");
        for v in ["NO", "NO2", "O3"] {
            assert_eq!(
                doc["models"]["Chem"]["variables"][v]["shape"],
                json!([set]),
                "{name} Chem.{v}"
            );
        }
    }
    for eq in rhs["models"]["Chem"]["equations"].as_array().unwrap() {
        let r = &eq["rhs"];
        assert_eq!(r["op"], "faq");
        assert_eq!(r["output_idx"], json!(["i"]));
        assert_eq!(r["ranges"], json!({"i": {"from": set}}));
    }
    let fields = jac["models"]["JacobianEval"]["variables"]
        .as_object()
        .unwrap();
    assert_eq!(fields.len(), 9);
    assert!(fields.values().all(|f| f["shape"] == json!([set])));
}

#[test]
fn pointwise_chemistry() {
    for case in ["auto", "named"] {
        let p = planned("pointwise_chemistry", case);
        let op = if case == "auto" {
            "default_pointwise"
        } else {
            "chemistry"
        };
        assert_eq!(p.operators.keys().collect::<Vec<_>>(), [op]);
        assert_eq!(p.model.shapes["Chem.NO"], ["cell"]);
        assert_eq!(p.axes.horizontal, ["cell"]);
        let terms = locality_classes(&p);
        let want: Vec<(&str, usize, usize, &str)> = vec![
            ("Chem.NO2", 0, 0, "Chem"),
            ("Chem.NO2", 0, 1, "Chem"),
            ("Chem.NO2", 1, 0, "Dep"),
            ("Chem.NO", 0, 0, "Chem"),
            ("Chem.NO", 0, 1, "Chem"),
            ("Chem.NO", 1, 0, "Dep"),
            ("Chem.O3", 0, 0, "Chem"),
            ("Chem.O3", 0, 1, "Chem"),
            ("Chem.O3", 1, 0, "Dep"),
        ];
        assert_eq!(terms.len(), 9);
        for (t, w) in terms.iter().zip(&want) {
            assert_eq!(
                (t.0.as_str(), t.1, t.2, t.3.as_str(), t.4),
                (w.0, w.1, w.2, w.3, "pointwise")
            );
        }
        let o = p.operator_json(op);
        same(&o["locality"], &json!({"class": "pointwise"}), "locality");
        same(&o["writes"], &json!(CHEM), "writes");
        same(
            &o["reads"],
            &json!([
                "Chem.NO",
                "Chem.NO2",
                "Chem.O3",
                "Chem.j",
                "Chem.k",
                "Dep.cellw",
                "Dep.kd"
            ]),
            "reads",
        );
        same(
            &o["stiffness"],
            &json!({"class": "stiff", "source": "reaction_systems"}),
            "stiffness",
        );
        let s = &o["structure"];
        assert_eq!(s["class"], "block_diagonal");
        assert_eq!(s["linear_in_u"], false);
        assert_eq!(s["depends_on_t"], false);
        assert_eq!(band_pairs(&o), chem_pairs());
        for b in s["bands"].as_array().unwrap() {
            same(&b["rows"], &json!([[1, 4]]), "rows");
            same(&b["row_idx"], &json!(["i"]), "row_idx");
            same(&b["col_idx"], &json!(["i"]), "col_idx");
        }
        same(&s["block"], &full_block(&CHEM), "block");
        same(&p.time_json(), &json!({"start": 0, "end": 3600}), "time");
        same(&p.step, &json!({"hit": []}), "step");
        let shards = if case == "auto" { 1 } else { 2 };
        same(
            &p.partition,
            &json!({"halo": {"cell": 0}, "ranks": [1, 1], "shards": {"root": shards}, "tiles": [1, 1]}),
            "partition",
        );
        same(&p.precision, &json!({"root": f64s()}), "precision");
        let schedule = if case == "auto" {
            json!({"alg": "Rosenbrock23", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "cell", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["default_pointwise"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}})
        } else {
            json!({"alg": "Rodas4", "control": {"abstol": 1e-9, "controller": "PI", "dt_scope": "cell", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["chemistry"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}})
        };
        same(&p.resolved_schedule, &schedule, case);
        same(
            &p.plan_json()["validation"],
            &validation(&[op]),
            "validation",
        );
        // The right-hand-side document: models Chem and Dep, the lifted
        // species with shape ["cell"], each equation a `faq` over `cell`.
        let rhs: Value = serde_json::from_slice(&p.documents[op].rhs).unwrap();
        let models: Vec<&String> = rhs["models"].as_object().unwrap().keys().collect();
        assert_eq!(models, ["Chem", "Dep"]);
        let chem = &rhs["models"]["Chem"];
        same(
            &chem["variables"]["NO2"],
            &json!({"type": "unknown", "shape": ["cell"], "default": 10.5}),
            "NO2",
        );
        let eqs = chem["equations"].as_array().unwrap();
        assert_eq!(eqs.len(), 3);
        for eq in eqs {
            same(
                &eq["rhs"]["ranges"],
                &json!({"i": {"from": "cell"}}),
                "ranges",
            );
            same(&eq["rhs"]["output_idx"], &json!(["i"]), "output_idx");
        }
        let jac: Value =
            serde_json::from_slice(p.documents[op].jacobian.as_ref().unwrap()).unwrap();
        let fields = jac["models"]["JacobianEval"]["variables"]
            .as_object()
            .unwrap();
        assert_eq!(fields.len(), 9);
        for f in fields.values() {
            same(
                f,
                &json!({"type": "unknown", "default": 0.0, "shape": ["cell"]}),
                "J_k",
            );
        }
    }
}

#[test]
fn periodic_stencil() {
    for case in ["auto", "partitioned"] {
        let p = planned("periodic_stencil", case);
        let op = if case == "auto" {
            "default_stencil"
        } else {
            "transport"
        };
        assert_eq!(p.operators.keys().collect::<Vec<_>>(), [op]);
        let o = p.operator_json(op);
        same(
            &o["locality"],
            &json!({"class": "stencil", "radius": {"lat": [0, 0], "lon": [3, 2]}}),
            "locality",
        );
        same(
            &o["reads"],
            &json!(["Transport.c", "Transport.dx", "Transport.q"]),
            "reads",
        );
        same(
            &o["terms"],
            &json!([{"variable": "Transport.q", "contribution": 0, "summand": 0, "provenance": "Transport", "locality": "stencil"}]),
            "terms",
        );
        let s = &o["structure"];
        assert_eq!(s["class"], "general");
        assert_eq!(s["linear_in_u"], true);
        assert_eq!(s["depends_on_t"], false);
        assert_eq!(s["bands"].as_array().unwrap().len(), 36);
        same(
            &s["stencil"],
            &json!({"footprint": [[-3, 0], [-2, 0], [-1, 0], [0, 0], [1, 0], [2, 0]]}),
            "footprint",
        );
        assert!(s.get("block").is_none() && s.get("column").is_none());
        // Six interior bands over lon 4–6, six per seam row with a literal
        // first column index.
        let bands = s["bands"].as_array().unwrap();
        let interior = bands
            .iter()
            .filter(|b| b["rows"] == json!([[4, 6], [1, 2], [1, 2]]))
            .count();
        assert_eq!(interior, 6);
        for r in [1, 2, 3, 7, 8] {
            let seam: Vec<&Value> = bands
                .iter()
                .filter(|b| b["rows"] == json!([[r, r], [1, 2], [1, 2]]))
                .collect();
            assert_eq!(seam.len(), 6, "seam row {r}");
            assert!(seam.iter().all(|b| b["col_idx"][0].is_i64()));
        }
        same(&p.time_json(), &json!({"start": 0, "end": 0.5}), "time");
        let (grid, step, schedule, stiffness) = if case == "auto" {
            (
                [1, 1],
                json!({"hit": []}),
                json!({"alg": "SSPRK43", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "leaf": ["default_stencil"]}),
                json!({"class": "nonstiff", "source": "gershgorin"}),
            )
        } else {
            (
                [2, 1],
                json!({"dt": 0.1, "hit": []}),
                json!({"alg": "SSPRK33", "control": {"abstol": 0.000001, "dt_scope": "global", "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "dt": 0.01, "id": "root", "leaf": ["transport"]}),
                json!({"class": "nonstiff", "source": "run_config"}),
            )
        };
        same(&o["stiffness"], &stiffness, "stiffness");
        same(&p.step, &step, "step");
        same(
            &p.partition,
            &json!({"halo": {"lat": 0, "lon": 3}, "ranks": grid, "shards": {}, "tiles": grid}),
            "partition",
        );
        same(&p.resolved_schedule, &schedule, case);
        same(&p.precision, &json!({"root": f64s()}), "precision");
        assert_eq!(
            p.reference_steps["root"],
            if case == "auto" { 0.5 } else { 0.01 }
        );
        // ρ = (c/dx) Σ|w| = 1.375 (expected.md).
        if case == "auto" {
            let rho = &p.report["validation"]["gershgorin"][op]["rho"];
            for r in rho.as_array().unwrap() {
                assert!((r.as_f64().unwrap() - 1.375).abs() < 1e-12);
            }
        }
        let jac: Value =
            serde_json::from_slice(p.documents[op].jacobian.as_ref().unwrap()).unwrap();
        assert_eq!(
            jac["models"]["JacobianEval"]["variables"]
                .as_object()
                .unwrap()
                .len(),
            36
        );
        let rhs: Value = serde_json::from_slice(&p.documents[op].rhs).unwrap();
        let eqs = rhs["models"]["Transport"]["equations"].as_array().unwrap();
        assert_eq!(eqs.len(), 2);
        assert_eq!(eqs[1]["lhs"], json!({"op": "ic", "args": ["Transport.q"]}));
    }
}

/// A column operator lists the vertical axis's face sets (D153), which a
/// banded leaf's columns hold beside the axis; a frozen operator's
/// structure is written as any other's.
#[test]
fn toy_column_staggered() {
    for case in ["trbdf2", "rodas4"] {
        let p = planned("toy_column_staggered", case);
        let o = p.operator_json("dyn");
        same(&o["locality"], &json!({"class": "column"}), "locality");
        same(
            &o["structure"]["column"],
            &json!({"axis": "lev", "faces": ["lev_nodes"], "kl": 1, "ku": 1, "other": ["soil"]}),
            "column",
        );
        same(&o["writes"], &json!(["Col.th", "Col.w"]), "dyn writes");
        same(
            &p.operator_json("phys")["writes"],
            &json!(["Col.Ts", "Col.Tsk", "Col.q"]),
            "phys writes",
        );
    }
}

/// A column operator lists the model's other axes (D191), which a banded
/// leaf's columns keep inside a level or in a border; with no horizontal
/// axis, `x` is one. A stiff leaf of column operators resolves an omitted
/// `linsolve` to `banded` whatever its states' shapes.
#[test]
fn toy_column_mixed() {
    for (case, other) in [
        ("mixed", json!(["bin", "comp", "soil"])),
        ("bordered", json!(["bin", "comp", "soil"])),
        ("single", json!(["bin", "comp", "soil", "x"])),
    ] {
        let p = planned("toy_column_mixed", case);
        for (name, kl) in [("mix", 1), ("land", 0)] {
            let o = p.operator_json(name);
            same(&o["locality"], &json!({"class": "column"}), "locality");
            same(
                &o["structure"]["column"],
                &json!({"axis": "lev", "faces": ["lev_nodes"], "kl": kl, "ku": kl, "other": other}),
                "column",
            );
        }
    }
    let p = planned("toy_column_mixed", "auto");
    same(
        &p.resolved_schedule["linsolve"],
        &json!({"banded": {}}),
        "linsolve",
    );
}

/// A pointwise leaf over states of mixed shapes whose operator has a
/// `cell_block` structure has `cell_block` storage (D179): an omitted
/// `linsolve` resolves to `block_lu` by the table's pointwise row, and its
/// `dt_scope` stays `global`, since it has no lanes.
#[test]
fn cell_block_leaf() {
    let p = planned("cell_block_leaf", "rodas4");
    let o = p.operator_json("cond");
    same(&o["locality"], &json!({"class": "pointwise"}), "locality");
    assert_eq!(o["structure"]["class"], "cell_block");
    same(
        &o["structure"]["block"]["cell_axes"],
        &json!(["lev"]),
        "cell axes",
    );
    let leaf = &p.resolved_schedule;
    same(
        &leaf["linsolve"],
        &json!({"block_lu": {"pivot": true, "refine": 0}}),
        "linsolve",
    );
    same(&leaf["control"]["dt_scope"], &json!("global"), "dt_scope");
}

/// The 18 scalar unknowns per cell block exceed the automatic threshold,
/// so this leaf takes `sparse_block_lu` and keeps a global step size.
#[test]
fn cell_block_wide() {
    let p = planned("cell_block_wide", "rodas4");
    let block = &p.operator_json("cond")["structure"]["block"];
    assert_eq!(block["vars"].as_array().unwrap().len(), 17);
    assert_eq!(block["elements"].as_array().unwrap().len(), 18);
    let leaf = &p.resolved_schedule;
    same(
        &leaf["linsolve"],
        &json!({"sparse_block_lu": {"refine": 0}}),
        "linsolve",
    );
    same(&leaf["control"]["dt_scope"], &json!("global"), "dt_scope");
}

#[test]
fn column_contraction() {
    let p = planned("column_contraction", "auto");
    let o = p.operator_json("default_column");
    same(&o["locality"], &json!({"class": "column"}), "locality");
    same(&o["reads"], &json!(["Mix.kmix", "Mix.q"]), "reads");
    let s = &o["structure"];
    assert_eq!(s["class"], "general");
    assert_eq!(s["linear_in_u"], true);
    assert_eq!(s["depends_on_t"], false);
    same(
        &s["column"],
        &json!({"axis": "lev", "kl": 4, "ku": 4}),
        "column",
    );
    let bands = s["bands"].as_array().unwrap();
    assert_eq!(bands.len(), 2);
    same(&bands[0]["col_idx"], &json!(["i", "j", "k"]), "diagonal");
    let contracted = bands[1]["contracted"].as_array().unwrap();
    assert_eq!(contracted.len(), 1);
    assert_eq!(
        (&contracted[0][1], &contracted[0][2]),
        (&json!(1), &json!(5))
    );
    assert_eq!(bands[1]["col_idx"][2], contracted[0][0]);
    same(
        &o["stiffness"],
        &json!({"class": "stiff", "source": "gershgorin"}),
        "stiffness",
    );
    same(&p.step, &json!({"dt": 600, "hit": []}), "step");
    same(
        &p.partition,
        &json!({"halo": {"lat": 0, "lon": 0}, "ranks": [1, 1], "shards": {"root": 1}, "tiles": [1, 1]}),
        "partition",
    );
    assert_eq!(p.reference_steps["root"], 600.0);
    same(
        &p.resolved_schedule,
        &json!({"alg": "TRBDF2", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["default_column"], "linsolve": {"banded": {}}}),
        "schedule",
    );
    // ρ = 0.32 (expected.md).
    let rho = &p.report["validation"]["gershgorin"]["default_column"]["rho"];
    assert!((rho[0].as_f64().unwrap() - 0.32).abs() < 1e-12);
    // The contracted band field has the row's index sets and one of extent 5.
    let jac: Value =
        serde_json::from_slice(p.documents["default_column"].jacobian.as_ref().unwrap()).unwrap();
    let shape = jac["models"]["JacobianEval"]["variables"]["J_2"]["shape"].clone();
    assert_eq!(
        &shape.as_array().unwrap()[..3],
        &[json!("lon"), json!("lat"), json!("lev")]
    );
    let extra = shape[3].as_str().unwrap();
    assert_eq!(
        jac["index_sets"][extra],
        json!({"kind": "interval", "size": 5})
    );
}

#[test]
fn reseact_shaped() {
    for case in ["auto", "named"] {
        let p = planned("reseact_shaped", case);
        let names = if case == "auto" {
            ["default_column", "default_pointwise", "default_stencil"]
        } else {
            ["mixing", "chemistry", "transport"]
        };
        let [col, pw, st] = names;
        let mut sorted = names.to_vec();
        sorted.sort();
        assert_eq!(p.operators.keys().collect::<Vec<_>>(), sorted);
        let terms = locality_classes(&p);
        assert_eq!(terms.len(), 18);
        for species in CHEM {
            let mine: Vec<_> = terms.iter().filter(|t| t.0 == species).collect();
            let want = [
                (0, 0, "Chem", "pointwise"),
                (0, 1, "Chem", "pointwise"),
                (1, 0, "Dep", "pointwise"),
                (2, 0, "Transport", "stencil"),
                (2, 1, "Transport", "stencil"),
                (3, 0, "Mix", "column"),
            ];
            for (t, w) in mine.iter().zip(want) {
                assert_eq!((t.1, t.2, t.3.as_str(), t.4), w, "{species}");
            }
        }
        let o = |n| p.operator_json(n);
        same(
            &o(st)["locality"],
            &json!({"class": "stencil", "radius": {"lat": [1, 0], "lon": [3, 2]}}),
            "stencil",
        );
        same(
            &o(st)["reads"],
            &json!([
                "Chem.NO",
                "Chem.NO2",
                "Chem.O3",
                "Transport.c",
                "Transport.dx",
                "Transport.dy",
                "Transport.v"
            ]),
            "stencil reads",
        );
        same(
            &o(st)["structure"]["stencil"],
            &json!({"footprint": [[-3, 0], [-2, 0], [-1, 0], [0, -1], [0, 0], [1, 0], [2, 0]]}),
            "footprint",
        );
        assert_eq!(o(st)["structure"]["class"], "general");
        assert_eq!(o(st)["structure"]["linear_in_u"], true);
        same(
            &o(col)["reads"],
            &json!(["Chem.NO", "Chem.NO2", "Chem.O3", "Mix.kmix"]),
            "column reads",
        );
        same(
            &o(col)["structure"]["column"],
            &json!({"axis": "lev", "kl": 3, "ku": 3}),
            "column",
        );
        assert_eq!(o(col)["structure"]["class"], "general");
        same(
            &o(col)["stiffness"],
            &json!({"class": "nonstiff", "source": "gershgorin"}),
            "column stiffness",
        );
        same(
            &o(pw)["reads"],
            &json!(["Chem.NO", "Chem.NO2", "Chem.O3", "Chem.j", "Chem.k", "Dep.vd"]),
            "pointwise reads",
        );
        assert_eq!(o(pw)["structure"]["class"], "block_diagonal");
        assert_eq!(o(pw)["structure"]["linear_in_u"], false);
        same(&o(pw)["structure"]["block"], &full_block(&CHEM), "block");
        for n in names {
            same(&o(n)["writes"], &json!(CHEM), n);
        }
        let mut ops = names.to_vec();
        ops.sort();
        same(
            &p.plan_json()["validation"],
            &validation(&ops),
            "validation",
        );
        if case == "auto" {
            same(&p.step, &json!({"dt": 300, "hit": []}), "step");
            same(
                &p.partition,
                &json!({"halo": {"lat": 1, "lon": 3}, "ranks": [1, 1], "shards": {"root.1": 1, "root.2": 1}, "tiles": [1, 1]}),
                "partition",
            );
            same(
                &p.resolved_schedule,
                &json!({"id": "root", "sequence": [
                    {"alg": "SSPRK43", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "leaf": ["default_stencil"]},
                    {"alg": "Tsit5", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.1", "leaf": ["default_column"]},
                    {"alg": "Rosenbrock23", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "cell", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.2", "jacobian": "symbolic", "leaf": ["default_pointwise"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}
                ]}),
                "schedule",
            );
            same(
                &o(pw)["stiffness"],
                &json!({"class": "stiff", "source": "reaction_systems"}),
                "pw",
            );
            same(
                &o(st)["stiffness"],
                &json!({"class": "nonstiff", "source": "gershgorin"}),
                "stencil",
            );
            same(
                &p.precision,
                &json!({"root.0": f64s(), "root.1": f64s(), "root.2": f64s()}),
                "precision",
            );
        } else {
            same(&p.step, &json!({"dt": 300, "hit": ["output"]}), "step");
            same(
                &p.partition,
                &json!({"halo": {"lat": 1, "lon": 3}, "ranks": [2, 1], "shards": {"chem": 4, "root.1": 1}, "tiles": [1, 3]}),
                "partition",
            );
            same(
                &p.precision,
                &json!({"root.0": f64s(), "root.1": f64s(), "chem": {"factors": "f32", "jacobian": "f64", "rhs": "f64", "state": "f64", "tables": "f64"}}),
                "precision",
            );
            same(
                &p.resolved_schedule,
                &json!({"id": "root", "sequence": [
                    {"alg": "SSPRK43", "control": {"abstol": 0.000001, "controller": "PI", "dt0": 15, "dt_scope": "global", "maxiters": 1000000, "reltol": 0.0001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "leaf": ["transport"]},
                    {"alg": "Tsit5", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.1", "leaf": ["mixing"]},
                    {"alg": "Rosenbrock23", "control": {"abstol": 1e-9, "controller": "PI", "dt0": 0.5, "dt_scope": "global", "maxiters": 1000000, "reltol": 0.0001}, "domain": {"check_stages": false, "nonnegative": "all", "on_violation": "reject"}, "id": "chem", "jacobian": "symbolic", "leaf": ["chemistry"], "linsolve": {"block_lu": {"pivot": false, "refine": 0}}}
                ]}),
                "schedule",
            );
            same(
                &o(st)["stiffness"],
                &json!({"class": "nonstiff", "source": "run_config"}),
                "transport",
            );
            same(
                &o(pw)["stiffness"],
                &json!({"class": "stiff", "source": "run_config"}),
                "chemistry",
            );
        }
        // Each right-hand-side document declares Chem, Dep, Mix, Transport.
        for n in names {
            let rhs: Value = serde_json::from_slice(&p.documents[n].rhs).unwrap();
            let models: Vec<&String> = rhs["models"].as_object().unwrap().keys().collect();
            assert_eq!(models, ["Chem", "Dep", "Mix", "Transport"], "{n}");
        }
    }
}

#[test]
fn toy_robertson() {
    let p = planned("toy_robertson", "rodas4");
    let want = [
        ("Kinetics.y1", 0, 0),
        ("Kinetics.y1", 0, 1),
        ("Kinetics.y2", 0, 0),
        ("Kinetics.y2", 0, 1),
        ("Kinetics.y2", 0, 2),
        ("Kinetics.y3", 0, 0),
    ];
    let got: Vec<_> = p
        .terms
        .iter()
        .map(|t| (t.variable.as_str(), t.contribution, t.summand))
        .collect();
    assert_eq!(got, want);
    let o = p.operator_json("kinetics");
    same(
        &o["reads"],
        &json!([
            "Kinetics.k1",
            "Kinetics.k2",
            "Kinetics.k3",
            "Kinetics.y1",
            "Kinetics.y2",
            "Kinetics.y3"
        ]),
        "reads",
    );
    let pairs: Vec<(String, String)> = [
        ("y1", "y1"),
        ("y1", "y2"),
        ("y1", "y3"),
        ("y2", "y1"),
        ("y2", "y2"),
        ("y2", "y3"),
        ("y3", "y2"),
    ]
    .iter()
    .map(|(r, c)| (format!("Kinetics.{r}"), format!("Kinetics.{c}")))
    .collect();
    assert_eq!(band_pairs(&o), pairs);
    let pattern = json!([
        [1, 1],
        [1, 2],
        [1, 3],
        [2, 1],
        [2, 2],
        [2, 3],
        [3, 2],
        [3, 3]
    ]);
    same(
        &o["structure"]["block"],
        &json!({"vars": ["Kinetics.y1", "Kinetics.y2", "Kinetics.y3"], "ordering": [1, 2, 3], "pattern": pattern, "lu_pattern": pattern}),
        "block",
    );
    assert_eq!(o["structure"]["linear_in_u"], false);
    assert_eq!(o["structure"]["depends_on_t"], false);
    same(&p.time_json(), &json!({"start": 0, "end": 40}), "time");
    same(&p.step, &json!({"dt": 40, "hit": []}), "step");
    same(
        &p.partition,
        &json!({"ranks": [1, 1], "shards": {"root": 1}, "tiles": [1, 1]}),
        "partition",
    );
    same(
        &p.inputs["model"]["path"],
        &json!("../../../toys/robertson.esm"),
        "path",
    );
    same(
        &p.resolved_schedule,
        &json!({"alg": "Rodas4", "control": {"abstol": 1e-10, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["kinetics"], "linsolve": {"dense_lu": {}}}),
        "schedule",
    );
}

#[test]
fn toy_advection_reaction() {
    let p = planned("toy_advection_reaction", "strang");
    let o = p.operator_json("transport");
    same(
        &o["locality"],
        &json!({"class": "stencil", "radius": {"cell": [1, 0]}}),
        "locality",
    );
    same(
        &o["reads"],
        &json!(["Reaction.A", "Transport.dx", "Transport.v"]),
        "reads",
    );
    let s = &o["structure"];
    assert_eq!(s["class"], "general");
    assert_eq!(s["bands"].as_array().unwrap().len(), 4);
    same(
        &s["stencil"],
        &json!({"footprint": [[-1], [0]]}),
        "footprint",
    );
    assert_eq!(s["linear_in_u"], true);
    same(
        &o["stiffness"],
        &json!({"class": "nonstiff", "source": "run_config"}),
        "stiffness",
    );
    let r = p.operator_json("reaction");
    same(
        &r["structure"]["block"],
        &full_block(&["Reaction.A", "Reaction.B"]),
        "block",
    );
    assert_eq!(r["structure"]["linear_in_u"], true);
    same(
        &p.partition,
        &json!({"halo": {"cell": 1}, "ranks": [1, 1], "shards": {"root.1": 1}, "tiles": [1, 1]}),
        "partition",
    );
    same(&p.step, &json!({"dt": 0.05, "hit": []}), "step");
    same(
        &p.resolved_schedule,
        &json!({"id": "root", "strang": [
            {"alg": "SSPRK43", "control": {"abstol": 1e-12, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 1e-10}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "leaf": ["transport"]},
            {"alg": "Rodas4", "control": {"abstol": 1e-12, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 1e-10}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.1", "jacobian": "symbolic", "leaf": ["reaction"], "linsolve": {"block_lu": {"pivot": false, "refine": 0}}}
        ]}),
        "schedule",
    );
    assert_eq!(p.reference_steps["root.0"], 0.025);
    assert_eq!(p.reference_steps["root.1"], 0.05);
}

#[test]
fn auto_schedule_restricts_cross_leaf_jacobian() {
    let p = plan_observed_shape_variant("toy_advection_reaction", "strang", |model, config| {
        // Transport writes A. Reaction now writes only B, but still reads A.
        model["models"]["Reaction"]["equations"]
            .as_array_mut()
            .unwrap()
            .remove(0);
        model["coupling"][0]["require_match"] = json!(false);
        config["schedule"] = json!("auto");
    })
    .unwrap();
    assert_eq!(p.documents["reaction"].jacobian_kind, "split_jacobian");
    let rho = p.report["validation"]["gershgorin"]["reaction"]["rho"]
        .as_array()
        .unwrap();
    assert!(!rho.is_empty());
    assert!(rho.iter().all(|r| r.as_f64() == Some(25.0)), "{rho:?}");
}

#[test]
fn toy_photostationary_cells() {
    let p = planned("toy_photostationary_cells", "kvaerno4");
    assert_eq!(p.terms.len(), 3);
    let o = p.operator_json("photochemistry");
    let s = &o["structure"];
    assert_eq!(s["class"], "block_diagonal");
    assert_eq!(s["depends_on_t"], true);
    assert_eq!(s["linear_in_u"], false);
    same(
        &s["block"],
        &full_block(&["Photo.NO", "Photo.NO2", "Photo.O3"]),
        "block",
    );
    same(
        &p.resolved_schedule,
        &json!({"alg": "Kvaerno4", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["photochemistry"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}),
        "schedule",
    );
    same(
        &p.partition,
        &json!({"halo": {"cell": 0}, "ranks": [1, 1], "shards": {"root": 1}, "tiles": [1, 1]}),
        "partition",
    );
}

/// D188: production planning makes the structural checks only. Under
/// `validate: "full"` the numerical check of the bands runs too; its
/// outcome goes to the report and the plan is the same.
#[test]
fn validate_full_adds_the_band_check_to_the_report_only() {
    let path = run_config("assembly_inline", "frozen");
    let structural = plan(&path, &Options::default(), &AstDiffBands).unwrap();
    let full = plan(
        &path,
        &Options {
            validate: Validate::Full,
            ..Options::default()
        },
        &AstDiffBands,
    )
    .unwrap();
    assert_eq!(canon(&structural.plan_json()), canon(&full.plan_json()));
    let operators = |p: &Planned| p.report["validation"]["operators"].clone();
    assert_eq!(operators(&structural), json!({}));
    let checked = operators(&full);
    // pbl runs only frozen (D151) and has no Jacobian to check.
    assert!(checked["pbl"].is_null(), "{checked}");
    for op in ["radiation", "microphysics"] {
        assert_eq!(
            checked[op]["band_model"].as_array().unwrap().len(),
            3,
            "{op}"
        );
    }
    assert_eq!(Validate::parse("full"), Some(Validate::Full));
    assert_eq!(Validate::parse("structural"), Some(Validate::Structural));
    assert_eq!(Validate::parse("partial"), None);
}

/// D151: an operator the schedule runs only frozen gets no Jacobian
/// document, no `band_model` check and no band values; its stiffness, where
/// rules 1–3 do not classify it, is `nonstiff` from source `frozen`. The
/// operators the schedule advances keep theirs.
#[test]
fn frozen_only_operator_has_no_jacobian() {
    for case in ["frozen", "frozen_auto"] {
        let p = planned("assembly_inline", case);
        assert!(
            p.documents["pbl"].jacobian.is_none(),
            "{case}: pbl's Jacobian document"
        );
        for op in ["radiation", "microphysics"] {
            assert!(
                p.documents[op].jacobian.is_some(),
                "{case}: {op}'s Jacobian document"
            );
        }
        let checks: Vec<(String, String)> = p
            .validation
            .iter()
            .filter(|v| v["operator"] == "pbl")
            .map(|v| {
                (
                    v["check"].as_str().unwrap().to_string(),
                    v["operator"].to_string(),
                )
            })
            .collect();
        assert_eq!(
            checks,
            [("non_empty".to_string(), "\"pbl\"".to_string())],
            "{case}"
        );
        assert!(!p.validation.iter().any(|v| v["check"] == "band_model"));
        let u0 = vec![1.0; p.dofs().n];
        assert!(p
            .band_jacobian_at("pbl", &u0, 0.0, &numeric::Forcing::empty())
            .is_err());
        let stiffness = &p.operator_json("pbl")["stiffness"];
        let want = if case == "frozen" {
            json!({"class": "nonstiff", "source": "run_config"})
        } else {
            json!({"class": "nonstiff", "source": "frozen"})
        };
        assert_eq!(stiffness, &want, "{case}: pbl's stiffness");
    }
}

/// D152: a state the run config's `sampling_scale` names is sampled around
/// its scale; the plan is otherwise the one without the key.
#[test]
fn sampling_scale_moves_only_the_samples() {
    let a = planned("assembly_inline", "together");
    let b = planned("assembly_inline", "together_scaled");
    let strip = |p: &Planned| {
        let mut v: Value = serde_json::from_slice(&p.plan_bytes().unwrap()).unwrap();
        v["inputs"]["run_config"] = Value::Null;
        v
    };
    assert_eq!(strip(&a), strip(&b));
    let dofs = Dofs::new(&b.model);
    let u0 = initial_state(&b, &dofs);
    let scales: std::collections::BTreeMap<String, f64> =
        [("Asm.T".to_string(), 300.0), ("Asm.q".to_string(), 0.002)].into();
    let base = numeric::scaled_sampling_base(&u0, &dofs, &scales);
    let (qs, _) = &dofs.states["Asm.q"];
    let (ts, _) = &dofs.states["Asm.T"];
    assert_eq!((base[*qs], base[*ts]), (0.002, 300.0));
    for s in numeric::samples_around(&base, 0.0, 600.0) {
        assert!((0.001..0.003).contains(&s.u[*qs]), "{}", s.u[*qs]);
        assert!((150.0..450.0).contains(&s.u[*ts]), "{}", s.u[*ts]);
    }
}
