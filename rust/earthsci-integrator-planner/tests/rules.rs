//! Refusals and resolutions of the merged stage-1 spec (spec PR #22) that no
//! conformance fixture exercises: each case writes a run config (and, where
//! needed, a model) into Cargo's test directory and checks the code and the
//! pointer.

mod common;
#[allow(dead_code)]
#[path = "../build/lockfile.rs"]
mod lockfile;

use common::conformance;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::error::codes;
use earthsci_integrator_planner::{plan, Options, PlanError, Planned};
use serde_json::{json, Value};
use std::path::PathBuf;

fn dir(case: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("rules")
        .join(case);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(case: &str, model: Option<&Value>, rc: Value) -> Result<Planned, PlanError> {
    let d = dir(case);
    if let Some(m) = model {
        std::fs::write(d.join("model.esm"), serde_json::to_vec_pretty(m).unwrap()).unwrap();
    }
    let path = d.join("run.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    plan(&path, &Options::default(), &AstDiffBands)
}

fn refused(case: &str, model: Option<&Value>, rc: Value) -> (&'static str, String) {
    match run(case, model, rc) {
        Err(PlanError::Refused(r)) => (r.code, r.pointer),
        Err(e) => panic!("{case}: expected a refusal, got {e}"),
        Ok(_) => panic!("{case}: expected a refusal, got a plan"),
    }
}

#[test]
fn chained_parameter_maps_are_order_independent() {
    let mut model: Value = serde_json::from_slice(
        &std::fs::read(conformance().join("toys/chained_parameters.esm")).unwrap(),
    )
    .unwrap();
    let mut config: Value = serde_json::from_slice(
        &std::fs::read(conformance().join("run-configs/valid/chained-parameters.run.json"))
            .unwrap(),
    )
    .unwrap();
    config["model"] = json!("model.esm");
    let forward = run("chained_parameters", Some(&model), config.clone())
        .unwrap()
        .files()
        .unwrap();
    model["coupling"].as_array_mut().unwrap().reverse();
    let reverse = run("chained_parameters_reverse", Some(&model), config.clone())
        .unwrap()
        .files()
        .unwrap();

    let library = json!({
        "esm": "2.6.0",
        "metadata": { "name": "chained_parameter_map" },
        "coupling_roles": { "Host": {}, "Leaf": {} },
        "coupling": [model["coupling"][0]],
    });
    let imported_case = "chained_parameters_imported";
    std::fs::write(
        dir(imported_case).join("chain.esm"),
        serde_json::to_vec(&library).unwrap(),
    )
    .unwrap();
    let mut imported_model = model.clone();
    imported_model["coupling"].as_array_mut().unwrap().reverse();
    imported_model["coupling"][1] = json!({
        "type": "coupling_import",
        "ref": "./chain.esm",
        "bind": { "Host": "Host", "Leaf": "Leaf" },
    });
    let imported = run(imported_case, Some(&imported_model), config.clone())
        .unwrap()
        .files()
        .unwrap();

    for path in ["derived/leaf.rhs.esm", "derived/map.map.esm"] {
        assert_eq!(forward[path], reverse[path], "{path}");
        assert_eq!(forward[path], imported[path], "{path}");
        let doc: Value = serde_json::from_slice(&forward[path]).unwrap();
        earthsci_ast::esm_problem(
            &doc,
            (0.0, 2.0),
            earthsci_ast::ProblemOptions {
                compiler: Some(earthsci_ast::Compiler::Interpreter),
                program_build: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{path}: {e}"));
    }

    model["coupling"][1]["from"] = json!("Leaf.p");
    assert_eq!(
        refused("chained_parameters_cycle", Some(&model), config),
        (codes::MODEL_FLATTEN_FAILED, "/model".to_string())
    );
}

fn robertson() -> String {
    conformance()
        .join("toys/robertson.esm")
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

/// A run config on the Robertson toy with one Rodas4 leaf, with `extra`
/// merged in at the top level and `leaf` merged into the leaf.
fn rob(extra: Value, leaf: Value) -> Value {
    let mut node = json!({"leaf": "kinetics", "alg": "Rodas4"});
    for (k, v) in leaf.as_object().unwrap() {
        node[k] = v.clone();
    }
    let mut rc = json!({
        "esm_integrator": "0.1.0",
        "model": robertson(),
        "operators": {"kinetics": {"select": {"components": "Kinetics"}}},
        "schedule": node,
    });
    for (k, v) in extra.as_object().unwrap() {
        rc[k] = v.clone();
    }
    rc
}

fn box_model(params: Value, events: bool) -> Value {
    let mut m = json!({
        "esm": "1.3.0",
        "metadata": {"name": "box"},
        "models": {"Box": {
            "variables": {"u": {"type": "unknown", "default": 1.5}},
            "equations": [{"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": {"op": "*", "args": [-1, "k", "u"]}}]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    for (k, v) in params.as_object().unwrap() {
        m["models"]["Box"]["variables"][k] = v.clone();
    }
    if events {
        m["models"]["Box"]["discrete_events"] = json!([{
            "name": "halve",
            "trigger": {"type": "preset_times", "times": [0.5]},
            "affects": [{"lhs": "u", "rhs": {"op": "*", "args": [{"op": "Pre", "args": ["u"]}, 0.5]}}]
        }]);
    }
    m
}

fn box_rc() -> Value {
    json!({"esm_integrator": "0.1.0", "model": "model.esm",
           "schedule": {"leaf": "default_pointwise", "alg": "Rodas4"}})
}

/// §4 step 6: a crossing rule on any parameter takes the more specific
/// code, whatever the parameter order, but not ahead of events.
#[test]
fn crossing_updates() {
    let params = json!({
        "a": {"type": "parameter", "default": 0.5, "shape": [],
              "update": {"kind": "schedule", "times": [0.5], "expression": 0.25}},
        "k": {"type": "parameter", "default": 0.5,
              "update": {"kind": "crossing", "when": {"op": "-", "args": ["u", 1]}, "expression": 0.25}}
    });
    assert_eq!(
        refused(
            "crossing",
            Some(&box_model(params.clone(), false)),
            box_rc()
        ),
        (codes::UNSUPPORTED_CROSSING_UPDATE, "/model".into())
    );
    assert_eq!(
        refused("crossing-event", Some(&box_model(params, true)), box_rc()),
        (codes::UNSUPPORTED_EVENT, "/model".into())
    );
}

/// §4 step 1: a schema failure is at the empty pointer.
#[test]
fn schema_failure_at_root() {
    assert_eq!(
        refused("schema", None, rob(json!({"bogus": 1}), json!({}))),
        (codes::RUN_CONFIG_INVALID, String::new())
    );
    assert_eq!(
        refused("schema-deep", None, rob(json!({}), json!({"alg": "Nope"}))),
        (codes::RUN_CONFIG_INVALID, String::new())
    );
}

/// §7.1 rule 2, in its order.
#[test]
fn rule_2_names() {
    // An operator's bind_dt key that is a state, not a parameter.
    let ops = json!({"operators": {"kinetics": {
        "select": {"components": "Kinetics"}, "bind_dt": {"Kinetics.y1": "node"}}}});
    assert_eq!(
        refused("bind-op", None, rob(ops.clone(), json!({}))),
        (
            codes::NAME_WRONG_KIND,
            "/operators/kinetics/bind_dt/Kinetics.y1".into()
        )
    );
    // It comes before a bad step duration name.
    let mut both = ops;
    both["step"] = json!({"dt": "Nope.dt"});
    assert_eq!(
        refused("bind-op-first", None, rob(both, json!({}))),
        (
            codes::NAME_WRONG_KIND,
            "/operators/kinetics/bind_dt/Kinetics.y1".into()
        )
    );
    assert_eq!(
        refused(
            "step-dt",
            None,
            rob(json!({"step": {"dt": "Nope.dt"}}), json!({}))
        ),
        (codes::NAME_UNRESOLVED, "/step/dt".into())
    );
    // A parameter duration must be positive: run_config_invalid.
    assert_eq!(
        refused(
            "output-saveat",
            None,
            rob(json!({"output": {"saveat": "Kinetics.y1"}}), json!({}))
        ),
        (codes::NAME_WRONG_KIND, "/output/saveat".into())
    );
    // Node keys: bind_dt, abstol, nonnegative.
    assert_eq!(
        refused(
            "bind-leaf",
            None,
            rob(json!({}), json!({"bind_dt": {"Nope.k": "node"}}))
        ),
        (codes::NAME_UNRESOLVED, "/schedule/bind_dt/Nope.k".into())
    );
    assert_eq!(
        refused(
            "abstol",
            None,
            rob(
                json!({}),
                json!({"control": {"abstol": {"Kinetics.y1": 1e-8, "Kinetics.k1": 1e-8}}})
            )
        ),
        (
            codes::NAME_WRONG_KIND,
            "/schedule/control/abstol/Kinetics.k1".into()
        )
    );
    assert_eq!(
        refused(
            "nonneg",
            None,
            rob(
                json!({}),
                json!({"domain": {"nonnegative": ["Kinetics.y1", "Nope.x"]}})
            )
        ),
        (
            codes::NAME_UNRESOLVED,
            "/schedule/domain/nonnegative/1".into()
        )
    );
    // Precision keys: default, an operator or a node id; else name_unresolved.
    let ok = rob(
        json!({"precision": {"default": {"state": "f64"}, "kinetics": {"rhs": "f64"}, "root": {"tables": "f64"}}}),
        json!({}),
    );
    assert!(run("precision-ok", None, ok).is_ok());
    assert_eq!(
        refused(
            "precision-key",
            None,
            rob(json!({"precision": {"bogus": {"state": "f64"}}}), json!({}))
        ),
        (codes::NAME_UNRESOLVED, "/precision/bogus".into())
    );
}

/// §7.1: observed limits are resolved after the schedule's unsupported
/// constructs and before the operator rules: a map node naming a term
/// operator is reported only after the limit (D132).
#[test]
fn step_limits() {
    let solve = json!({"sequence": [
        {"map": "kinetics"},
        {"leaf": "kinetics", "alg": "Rodas4"}]});
    let mut rc = rob(json!({"step": {"limits": ["Kinetics.y1"]}}), json!({}));
    rc["schedule"] = solve;
    assert_eq!(
        refused("limits-after-solve", None, rc),
        (codes::NAME_WRONG_KIND, "/step/limits/0".into())
    );
    assert_eq!(
        refused(
            "limit-state",
            None,
            rob(
                json!({"step": {"limits": [{"max": 1}, "Kinetics.y1"]}}),
                json!({})
            )
        ),
        (codes::NAME_WRONG_KIND, "/step/limits/1".into())
    );
    assert_eq!(
        refused(
            "limit-unknown",
            None,
            rob(json!({"step": {"limits": ["Nope.x"]}}), json!({}))
        ),
        (codes::NAME_UNRESOLVED, "/step/limits/0".into())
    );
    let mut rc = rob(json!({"step": {"dt": 40}}), json!({}));
    rc["schedule"] =
        json!({"subcycle": {"leaf": "kinetics", "alg": "Rodas4"}, "limits": ["Kinetics.y3"]});
    assert_eq!(
        refused("subcycle-limit", None, rc),
        (codes::NAME_WRONG_KIND, "/schedule/limits/0".into())
    );
}

/// §7.1: an IMEXEuler leaf without imex.
#[test]
fn imex_euler_without_imex() {
    assert_eq!(
        refused(
            "imex-missing",
            None,
            rob(json!({}), json!({"alg": "IMEXEuler", "dt": 1}))
        ),
        (codes::IMEX_PARTITION_INVALID, "/schedule".into())
    );
}

/// §7.1: a leaf with a dt has no controller, dt0, dtmin or dtmax.
#[test]
fn fixed_dt_leaf_drops_adaptive_controls() {
    let p = run(
        "fixed-controls",
        None,
        rob(
            json!({"step": {"dt": 40}}),
            json!({"dt": 1, "linsolve": "dense_lu", "control": {"controller": "I", "dt0": 0.1, "dtmin": 0.01, "dtmax": 2, "maxiters": 7}}),
        ),
    )
    .unwrap();
    let s = p.resolve_schedule(None).unwrap();
    assert_eq!(
        s["control"],
        json!({"abstol": 0.000001, "dt_scope": "global", "maxiters": 7, "reltol": 0.001})
    );
}

/// §7.4: a partition.shards entry for a coupled node, or an operator a
/// coupled node names, is run_config_invalid.
#[test]
fn coupled_shards_refused() {
    let mut rc = rob(json!({"partition": {"shards": {"kinetics": 2}}}), json!({}));
    rc["schedule"] = json!({"coupled": "kinetics", "alg": "Rodas4"});
    assert_eq!(
        refused("coupled-op", None, rc.clone()),
        (
            codes::RUN_CONFIG_INVALID,
            "/partition/shards/kinetics".into()
        )
    );
    rc["partition"] = json!({"shards": {"root": 2}});
    assert_eq!(
        refused("coupled-id", None, rc.clone()),
        (codes::RUN_CONFIG_INVALID, "/partition/shards/root".into())
    );
    rc["partition"] = json!({});
    let p = run("coupled-none", None, rc).unwrap();
    assert_eq!(p.partition["shards"], json!({}));
}

/// §7.4: shard_size cells count horizontal dimensions, plus the vertical one
/// for a pointwise leaf only.
#[test]
fn shard_size_cells() {
    let model = conformance()
        .join("plans/fixtures/reseact_shaped/model.esm")
        .canonicalize()
        .unwrap();
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": model.to_string_lossy(),
        "axes": {"horizontal": ["lon", "lat"], "vertical": "lev"},
        "operators": {
            "transport": {"select": {"components": "Transport"}},
            "mixing": {"select": {"components": "Mix"}},
            "chemistry": {"select": {"components": ["Chem", "Dep"]}}
        },
        "step": {"dt": 300},
        "schedule": {"sequence": [
            {"leaf": "transport", "alg": "SSPRK43"},
            {"leaf": "mixing", "alg": "Tsit5", "partition": {"shard_size": 5}},
            {"leaf": "chemistry", "alg": "Rosenbrock23", "partition": {"shard_size": 10}}
        ]}
    });
    let p = run("shard-size", None, rc).unwrap();
    // Column leaf: lon × lat = 24 columns, ⌈24/5⌉ = 5. Pointwise leaf:
    // lon × lat × lev = 96 cells, ⌈96/10⌉ = 10.
    assert_eq!(p.partition["shards"], json!({"root.1": 5, "root.2": 10}));
}

/// §7.5: states of one leaf that declare different element types.
#[test]
fn mixed_element_types() {
    let m = json!({
        "esm": "1.3.0",
        "metadata": {"name": "mixed"},
        "models": {"Box": {
            "variables": {
                "u": {"type": "unknown", "default": 1.5, "element_type": "Float32"},
                "w": {"type": "unknown", "default": 1.5, "element_type": "Float64"},
                "k": {"type": "parameter", "default": 0.5}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": {"op": "*", "args": [-1, "k", "u"]}},
                {"lhs": {"op": "D", "args": ["w"], "wrt": "t"}, "rhs": {"op": "*", "args": [-1, "k", "w"]}}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let r = run("mixed-types", Some(&m), box_rc());
    match r {
        Err(PlanError::Refused(r)) => {
            assert_eq!(
                (r.code, r.pointer.as_str()),
                (codes::PRECISION_CONTRADICTS_DECLARATION, "/schedule")
            )
        }
        // EarthSciAST may refuse to load a mixed-precision model itself.
        other => panic!("{other:?}"),
    }
    let mut rc = box_rc();
    rc["precision"] = json!({"default": {"state": "f32"}});
    assert_eq!(
        refused("mixed-types-entry", Some(&m), rc),
        (
            codes::PRECISION_CONTRADICTS_DECLARATION,
            "/precision/default".into()
        )
    );
}

/// §7.5: `precision_conflict` is reported at the first operator entry, in
/// the leaf's operator order, that disagrees with the first entry setting
/// the role.
#[test]
fn precision_conflict_pointer() {
    let model = conformance()
        .join("plans/fixtures/cross_component_term/model.esm")
        .canonicalize()
        .unwrap();
    let rc = |precision: Value| {
        json!({
            "esm_integrator": "0.1.0",
            "model": model.to_string_lossy(),
            "operators": {
                "chemistry": {"select": {"components": "Chem"}},
                "deposition": {"select": {"components": "Dep"}},
                "scavenging": {"select": {"terms": ["coupling:0"], "variables": ["Chem.O3"]}}
            },
            "step": {"dt": 60},
            "precision": precision,
            // Leaf order differs from code-point order on purpose.
            "schedule": {"leaf": ["scavenging", "chemistry", "deposition"], "alg": "Rodas4", "linsolve": "dense_lu"}
        })
    };
    let at = |p: Value| refused("precision-conflict", None, rc(p));
    // First setter scavenging (f64); chemistry agrees; deposition disagrees.
    assert_eq!(
        at(
            json!({"scavenging": {"jacobian": "f64"}, "chemistry": {"jacobian": "f64"}, "deposition": {"jacobian": "f32"}})
        ),
        (codes::PRECISION_CONFLICT, "/precision/deposition".into())
    );
    // First setter scavenging; chemistry is the first to disagree, although
    // deposition agrees with chemistry.
    assert_eq!(
        at(
            json!({"scavenging": {"factors": "f64"}, "chemistry": {"factors": "f32"}, "deposition": {"factors": "f32"}})
        ),
        (codes::PRECISION_CONFLICT, "/precision/chemistry".into())
    );
    // scavenging sets nothing: chemistry is the first setter.
    assert_eq!(
        at(json!({"chemistry": {"tables": "f32"}, "deposition": {"tables": "f16"}})),
        (codes::PRECISION_CONFLICT, "/precision/deposition".into())
    );
}

/// Rule 3 checks the operator names of a leaf's `imex`, after its `frozen`
/// entries and before rule 6 checks the partition; locality names are not
/// operator names; an `imex` on another method is still checked by rule 3
/// but not by rule 6.
#[test]
fn imex_operator_names() {
    let imex = |v: Value| {
        rob(
            json!({"step": {"dt": 40}}),
            json!({"alg": "IMEXEuler", "dt": 1, "imex": v}),
        )
    };
    // An undefined operator in a list, even with a partition that is also bad.
    assert_eq!(
        refused(
            "imex-undef-list",
            None,
            imex(json!({"implicit": ["kinetics"], "explicit": ["kinetics", "ghost"]}))
        ),
        (
            codes::OPERATOR_UNDEFINED,
            "/schedule/imex/explicit/1".into()
        )
    );
    // `explicit` before `implicit`.
    assert_eq!(
        refused(
            "imex-undef-both",
            None,
            imex(json!({"implicit": "ghost1", "explicit": ["ghost2"]}))
        ),
        (
            codes::OPERATOR_UNDEFINED,
            "/schedule/imex/explicit/0".into()
        )
    );
    // A part written as one string.
    assert_eq!(
        refused(
            "imex-undef-string",
            None,
            imex(json!({"implicit": "ghost"}))
        ),
        (codes::OPERATOR_UNDEFINED, "/schedule/imex/implicit".into())
    );
    // A locality name is not checked by rule 3; the partition then fails
    // rule 6 (the explicit part is empty, kinetics is pointwise and in both).
    assert_eq!(
        refused(
            "imex-locality",
            None,
            imex(json!({"implicit": "pointwise", "explicit": "kinetics"}))
        ),
        (codes::IMEX_PARTITION_INVALID, "/schedule/imex".into())
    );
    // Frozen entries come before imex entries.
    let both = rob(
        json!({"step": {"dt": 40}}),
        json!({"alg": "IMEXEuler", "dt": 1, "frozen": [{"every": "ghost1", "period": 10}],
               "imex": {"implicit": ["ghost2"]}}),
    );
    assert_eq!(
        refused("imex-after-frozen", None, both),
        (codes::OPERATOR_UNDEFINED, "/schedule/frozen/0/every".into())
    );
    // On a leaf whose written alg is not IMEXEuler, rule 3 still checks imex
    let undefined = rob(
        json!({}),
        json!({"linsolve": "dense_lu", "imex": {"implicit": ["ghost"]}}),
    );
    assert_eq!(
        refused("imex-other-alg", None, undefined),
        (
            codes::OPERATOR_UNDEFINED,
            "/schedule/imex/implicit/0".into()
        )
    );
    // but rule 6 does not: a bad partition of defined operators is ignored.
    let ignored = rob(
        json!({}),
        json!({"linsolve": "dense_lu", "imex": {"implicit": ["kinetics"], "explicit": ["kinetics"]}}),
    );
    assert!(run("imex-ignored", None, ignored).is_ok());
}

/// spec/plan.md §6.1.3: the `unnamed_lift` fixture's model with its grid
/// declared as the index set `cell`, which no variable's shape names: the
/// only declared index set of the lift's size, so `flatten` names the
/// lift's dimension `cell`, and every derived document declares it and the
/// lifted `faq` ranges over it. (The fixture itself, with no index set,
/// covers the synthetic `_liftdim1_4`.)
#[test]
fn lift_onto_declared_unnamed_grid() {
    let path = conformance().join("plans/fixtures/unnamed_lift/model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    model["index_sets"] = json!({"cell": {"kind": "interval", "size": 4}});
    let rc = json!({"esm_integrator": "0.1.0", "model": "model.esm", "schedule": "auto"});
    let p = run("lift-declared-unnamed-grid", Some(&model), rc).unwrap();
    for x in &p.model.states {
        assert_eq!(p.model.shapes[x], ["cell"], "shape of {x}");
    }
    let sets = json!({"cell": {"kind": "interval", "size": 4}});
    for (op, d) in &p.documents {
        let rhs: Value = serde_json::from_slice(&d.rhs).unwrap();
        let jac: Value = serde_json::from_slice(d.jacobian.as_ref().unwrap()).unwrap();
        assert_eq!(rhs["index_sets"], sets, "{op}.rhs index_sets");
        assert_eq!(jac["index_sets"], sets, "{op}.jacobian index_sets");
        for eq in rhs["models"]["Chem"]["equations"].as_array().unwrap() {
            assert_eq!(
                eq["rhs"]["ranges"],
                json!({"i": {"from": "cell"}}),
                "{op} ranges"
            );
        }
    }
}

/// §5.5.3, D97: `cell` and `shard` plan on a pointwise leaf with
/// block_diagonal storage; an omitted or `"auto"` `dt_scope` resolves to
/// `global` on this leaf of scalars, which has no cells (D147); rule 19 refuses `cell` with a `bind_dt: "leaf"` parameter
/// and a `reshard` without `shard` scope, at the leaf's pointers.
#[test]
fn dt_scope_at_m3() {
    for (case, control, want) in [
        ("dt-scope-global", json!({"dt_scope": "global"}), "global"),
        ("dt-scope-auto", json!({"dt_scope": "auto"}), "global"),
        ("dt-scope-omitted", json!({}), "global"),
        ("dt-scope-cell", json!({"dt_scope": "cell"}), "cell"),
        ("dt-scope-shard", json!({"dt_scope": "shard"}), "shard"),
    ] {
        let p = run(case, None, rob(json!({}), json!({"control": control}))).unwrap();
        assert_eq!(p.operators["kinetics"].locality.class.as_str(), "pointwise");
        assert_eq!(p.resolved_schedule["control"]["dt_scope"], want, "{case}");
    }
    let p = run(
        "dt-scope-reshard",
        None,
        rob(
            json!({}),
            json!({"control": {"dt_scope": "shard"}, "partition": {"shards": 1, "reshard": {"every": 2}}}),
        ),
    )
    .unwrap();
    assert_eq!(
        p.plan_json()["partition"]["reshard"],
        json!({"root": {"every": 2}})
    );
    assert_eq!(
        refused(
            "reshard-cell",
            None,
            rob(json!({}), json!({"partition": {"reshard": {"every": 2}}}))
        ),
        (
            codes::RESHARD_WITHOUT_SHARD_SCOPE,
            "/schedule/partition/reshard".into()
        )
    );
}

/// §5.5.3, D97: on a pointwise leaf with block_diagonal storage and a
/// `bind_dt: "leaf"` parameter, its own or an operator's, an omitted or
/// `"auto"` `dt_scope` resolves to `global`; a given `cell` or `shard` is
/// refused, `dt_scope_bind_dt` (rule 19).
#[test]
fn dt_scope_with_bind_dt_leaf() {
    let bound = |control: Value| {
        let mut c = json!({"dt0": 0.0001});
        for (k, v) in control.as_object().unwrap() {
            c[k] = v.clone();
        }
        json!({"bind_dt": {"Kinetics.k1": "leaf"}, "control": c})
    };
    for (case, control) in [
        ("bind-dt-omitted", json!({})),
        ("bind-dt-auto", json!({"dt_scope": "auto"})),
        ("bind-dt-global", json!({"dt_scope": "global"})),
    ] {
        let p = run(case, None, rob(json!({}), bound(control))).unwrap();
        assert_eq!(
            p.resolved_schedule["control"]["dt_scope"], "global",
            "{case}"
        );
    }
    // The binding on the operator rather than the leaf.
    let mut rc = rob(json!({}), json!({"control": {"dt0": 0.0001}}));
    rc["operators"]["kinetics"]["bind_dt"] = json!({"Kinetics.k1": "leaf"});
    let p = run("bind-dt-operator", None, rc).unwrap();
    assert_eq!(p.resolved_schedule["control"]["dt_scope"], "global");
    for scope in ["cell", "shard"] {
        assert_eq!(
            refused(
                &format!("bind-dt-{scope}"),
                None,
                rob(json!({}), bound(json!({"dt_scope": scope})))
            ),
            (codes::DT_SCOPE_BIND_DT, "/schedule/control/dt_scope".into()),
            "{scope}"
        );
    }
    // A reshard sees the resolved `global`.
    let mut leaf = bound(json!({}));
    leaf["partition"] = json!({"reshard": {"every": 2}});
    assert_eq!(
        refused("bind-dt-reshard", None, rob(json!({}), leaf)),
        (
            codes::RESHARD_WITHOUT_SHARD_SCOPE,
            "/schedule/partition/reshard".into()
        )
    );
}

/// spec/plan.md §0.2: `plan.report.json` names the upstream versions this
/// build was compiled against, not the ones the spec names: earthsci-ast's
/// own constant, and the earthsci-astdiff version build.rs read from the
/// lock files above this build's `OUT_DIR` and this crate, by the rules of
/// `build/lockfile.rs` (tested in `tests/lockfile.rs`), here with the same
/// code. In this repository's usual layout that is the workspace's lock.
#[test]
fn report_names_the_built_versions() {
    let p = run("report-versions", None, rob(json!({}), json!({}))).unwrap();
    let up = &p.report["upstream"];
    assert_eq!(up["earthsci-ast"], earthsci_ast::LIBRARY_VERSION);
    let q = lockfile::Query {
        me: env!("CARGO_PKG_NAME"),
        my_version: env!("CARGO_PKG_VERSION"),
        dep: "earthsci-astdiff",
    };
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let r = lockfile::resolve(std::path::Path::new(env!("OUT_DIR")), &manifest, false, &q);
    assert_eq!(
        up["earthsci-astdiff"],
        r.version.as_deref().unwrap_or("unknown")
    );
    if std::env::var_os("CARGO_TARGET_DIR").is_none() {
        // The default target directory is inside the workspace.
        let workspace_lock = manifest.join("../Cargo.lock").canonicalize().unwrap();
        assert!(
            r.read
                .iter()
                .any(|l| l.canonicalize().ok().as_ref() == Some(&workspace_lock)),
            "{:?}",
            r.read
        );
        assert_ne!(up["earthsci-astdiff"], "unknown");
    }
    assert_eq!(p.report["version"], env!("CARGO_PKG_VERSION"));
}

/// §5.9.4: a residual's probe state takes the shape of its first candidate
/// (Box.x over `a`), and the bands' row and column indices are the
/// residual's cell names (`_r1`), not index-set names, so a second
/// candidate of the same extents over another set (Box.y over `b`) is a
/// diagonal partner too. Kuhn's search then gives residual 1 Box.y.
#[test]
fn diagonal_pairs_on_differently_named_index_sets() {
    let idx = |v: &str| json!({"op": "index", "args": [v, "c"]});
    let cell = |e: Value| json!({"lhs": {"op": "faq", "output_idx": ["c"], "args": [], "ranges": {"c": {"from": "a"}}, "expr": e}, "rhs": 0.0});
    let model = json!({
        "esm": "2.1.0", "metadata": {"name": "two_sets"},
        "index_sets": {"a": {"kind": "interval", "size": 2}, "b": {"kind": "interval", "size": 2}},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "shape": ["a"], "default": 0.0},
                "y": {"type": "unknown", "shape": ["b"], "default": 0.0}
            },
            "equations": [
                cell(json!({"op": "-", "args": [{"op": "+", "args": [idx("x"), idx("y")]}, 1]})),
                cell(json!({"op": "-", "args": [idx("x"), {"op": "*", "args": [2, idx("y")]}]}))
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm", "step": {"dt": 1},
        "operators": {"box": {"select": {"components": "Box"}}},
        "schedule": {"solve": "box", "unknowns": ["Box.x", "Box.y"], "method": {"newton": {}}}
    });
    let p = run("two_index_sets", Some(&model), rc).unwrap();
    let res = &p.plan_json()["operators"]["box"]["residuals"];
    let got: Vec<&str> = res
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["unknown"].as_str().unwrap())
        .collect();
    assert_eq!(got, ["Box.y", "Box.x"]);
}

#[test]
fn residual_rounding_uses_the_residual_magnitude() {
    // The finite-difference perturbation of x is only a few ulps of the
    // residual. With a zero rounding floor the planner refuses its
    // exact band coefficient.
    let model = json!({
        "esm": "2.1.0", "metadata": {"name": "residual_rounding"},
        "models": {"Box": {
            "variables": {"x": {"type": "unknown", "default": 1.0}},
            "equations": [{"lhs": 0.0, "rhs": {"op": "+", "args": [1e10, "x"]}}]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm", "step": {"dt": 1},
        "operators": {"box": {"select": {"components": "Box"}}},
        "schedule": {"solve": "box", "unknowns": ["Box.x"], "method": {"newton": {}}}
    });
    run("residual_rounding", Some(&model), rc).expect("the residual band passes validation");
}

/// spec/plan.md §7.1: the consistent initialization of a coupled node with
/// two algebraic operators (the refusal fixture dae-initialize-two-operators
/// with other `initialize` methods): `picard`, `converged.rel_change` and a
/// `scale` naming a variable are refused at their keys, and an omitted
/// `linsolve` resolves to dense_lu.
#[test]
fn dae_initialize_two_operators() {
    let src = conformance().join("plans/refusals/dae-initialize-two-operators");
    let model: Value =
        serde_json::from_slice(&std::fs::read(src.join("model.esm")).unwrap()).unwrap();
    let base: Value =
        serde_json::from_slice(&std::fs::read(src.join("run.json")).unwrap()).unwrap();
    let with = |ini: Value| {
        let mut rc = base.clone();
        rc["schedule"]["initialize"] = ini;
        rc
    };
    for (case, ini, at) in [
        (
            "dae_init_picard",
            json!({"picard": {"freeze": ["Box.y"]}}),
            "/schedule/initialize/picard",
        ),
        (
            "dae_init_rel_change",
            json!({"newton": {}, "converged": {"rel_change": "Box.y", "tol": 1e-6}}),
            "/schedule/initialize/converged/rel_change",
        ),
        (
            "dae_init_scale",
            json!({"newton": {}, "scale": {"Box.w": 2.0, "Box.y": "Box.k"}}),
            "/schedule/initialize/scale/Box.y",
        ),
        (
            "dae_init_sparse_block_lu",
            json!({"newton": {}, "linsolve": {"sparse_block_lu": {}}}),
            "/schedule/initialize/linsolve",
        ),
    ] {
        assert_eq!(
            refused(case, Some(&model), with(ini)),
            (codes::UNSUPPORTED_DAE_INITIALIZE, at.to_string()),
            "{case}"
        );
    }
    let p = run(
        "dae_init_auto",
        Some(&model),
        with(json!({"newton": {}, "scale": {"Box.w": 2.0}})),
    )
    .unwrap();
    assert_eq!(
        p.plan_json()["schedule"]["initialize"]["linsolve"],
        json!({"dense_lu": {}})
    );
}

/// D144, §5.1.2 rule 2: an inline observed that a term keeps as a reference
/// (one summand, inside a product) counts as the names its definition reads,
/// so `Asm.rho · Asm.th_phys` with `Asm.th_phys = Rad.heat` is owned by
/// `Rad`, not by the inline assembly.
#[test]
fn inline_reference_owned_through_its_definition() {
    let p = |d: f64| json!({"type": "parameter", "default": d});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "inline_ref"},
        "models": {
            "Asm": {
                "variables": {
                    "T": {"type": "unknown", "default": 290.0},
                    "rho": p(1.2), "rad_heat": p(0.0), "pbl_heat": p(0.0),
                    "dT": {"type": "unknown"}, "th_phys": {"type": "unknown"}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["T"], "wrt": "t"}, "rhs": "dT"},
                    {"lhs": "th_phys", "rhs": "rad_heat"},
                    {"lhs": "dT", "rhs": {"op": "+", "args": [{"op": "*", "args": ["rho", "th_phys"]}, "pbl_heat"]}}
                ]
            },
            "Rad": {
                "variables": {"k": p(0.0002), "T_in": p(290.0), "heat": {"type": "unknown"}},
                "equations": [{"lhs": "heat", "rhs": {"op": "*", "args": [-1, "k", {"op": "-", "args": ["T_in", 250]}]}}]
            },
            "Pbl": {
                "variables": {"k": p(0.0001), "T_in": p(290.0), "heat": {"type": "unknown"}},
                "equations": [{"lhs": "heat", "rhs": {"op": "*", "args": [-1, "k", {"op": "-", "args": ["T_in", 280]}]}}]
            }
        },
        "coupling": [
            {"type": "variable_map", "from": "Asm.T", "to": "Rad.T_in", "transform": "param_to_var"},
            {"type": "variable_map", "from": "Asm.T", "to": "Pbl.T_in", "transform": "param_to_var"},
            {"type": "variable_map", "from": "Rad.heat", "to": "Asm.rad_heat", "transform": "param_to_var"},
            {"type": "variable_map", "from": "Pbl.heat", "to": "Asm.pbl_heat", "transform": "param_to_var"}
        ],
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm", "inline": ["Asm"],
        "operators": {
            "radiation": {"select": {"components": "Rad"}},
            "pbl": {"select": {"components": "Pbl"}}
        },
        "step": {"dt": 60},
        "schedule": {"leaf": ["radiation", "pbl"], "alg": "ForwardEuler", "dt": "step"}
    });
    let planned = run("inline_reference_owner", Some(&model), rc).unwrap_or_else(|e| panic!("{e}"));
    let owners: Vec<(String, Option<String>)> = planned
        .terms
        .iter()
        .map(|t| (serde_json::to_string(&t.expr).unwrap(), t.owner.clone()))
        .collect();
    assert_eq!(owners.len(), 2, "{owners:?}");
    assert_eq!(owners[0].1.as_deref(), Some("Rad"), "{owners:?}");
    assert_eq!(owners[1].1.as_deref(), Some("Pbl"), "{owners:?}");
}
