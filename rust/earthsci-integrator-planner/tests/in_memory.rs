//! `plan_in_memory`, the planner with no filesystem (for wasm32): for every
//! plan fixture case, planning the run config's and the model's bytes gives
//! the files `plan` of the run config on disk gives, byte for byte.

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::error::codes::SUBCYCLE_GROUP_COUPLED;
use earthsci_integrator_planner::numeric;
use earthsci_integrator_planner::{plan, plan_in_memory, Options, PlanError};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

/// Every `<case>.run.json` under the fixtures.
fn cases() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in std::fs::read_dir(fixtures()).unwrap() {
        let dir = dir.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        for f in std::fs::read_dir(&dir).unwrap() {
            let f = f.unwrap().path();
            if f.to_string_lossy().ends_with(".run.json") {
                out.push(f);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn a_split_operator_frozen_in_an_auto_leaf_needs_no_jacobian() {
    let decay = |rate: f64| {
        json!({
            "variables":{"x":{"type":"unknown","default":1.0}},
            "equations":[{"lhs":{"op":"D","args":["x"],"wrt":"t"},
                          "rhs":{"op":"*","args":[rate,"x"]}}]
        })
    };
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-with-frozen-use"},
        "solver":{"time_span":{"start":0,"end":1}},
        "models":{"Slow":decay(-1.0),"Fast":decay(-2.0),"Other":decay(-3.0)}
    });
    let rc = json!({
        "esm_integrator":"0.1.0","model":"model.esm",
        "operators":{
            "slow":{"select":{"components":"Slow"}},
            "fast":{"select":{"components":"Fast"}},
            "other":{"select":{"components":"Other"}}
        },
        "schedule":{"sequence":[
            {"split_explicit":{"slow":"slow","fast":"fast","alg":"WRF_RK3","substeps":2}},
            {"leaf":"other","alg":"auto","frozen":["slow"]}
        ]},
        "step":{"dt":0.1}
    });
    let planned = plan_in_memory(
        "split.run.json",
        &serde_json::to_vec(&rc).unwrap(),
        &serde_json::to_vec(&model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    assert!(planned.documents["slow"].jacobian.is_none());
    assert_eq!(
        planned.stiffness["slow"].to_json()["source"],
        "split_explicit"
    );
    assert!(planned.documents["other"].jacobian.is_some());
}

#[test]
fn frozen_and_rhs_only_operators_keep_recurrence_structure() {
    let x = json!({"op":"index","args":["x","k"]});
    let lag = json!({"op":"index","args":["sweep",{"op":"-","args":["k",1]}]});
    let column = |expr| json!({"op":"faq","args":[],"output_idx":["k"],"ranges":{"k":{"from":"lev"}},"expr":expr});
    let mut model = json!({
        "esm":"1.3.0","metadata":{"name":"rhs-only-sweep"},
        "solver":{"time_span":{"start":0,"end":1}},
        "index_sets":{"lev":{"kind":"interval","size":4}},
        "models":{
            "Column":{
                "variables":{
                    "x":{"type":"unknown","shape":["lev"],"default":1.0},
                    "sweep":{"type":"unknown","shape":["lev"]}
                },
                "equations":[
                    {"lhs":"sweep","rhs":null},
                    {"lhs":{"op":"D","args":["x"],"wrt":"t"},
                     "rhs":column(json!({"op":"index","args":["sweep","k"]}))}
                ]
            },
            "Other":{
                "variables":{"y":{"type":"unknown","default":1.0}},
                "equations":[{"lhs":{"op":"D","args":["y"],"wrt":"t"},"rhs":"y"}]
            }
        }
    });
    let mut rc = json!({
        "esm_integrator":"0.1.0","model":"model.esm","axes":{"vertical":"lev"},
        "operators":{
            "phys":{"select":{"components":"Column"}},
            "other":{"select":{"components":"Other"}}
        },
        "step":{"dt":0.1}
    });
    let split = json!({
        "split_explicit":{"slow":"phys","fast":"other","alg":"WRF_RK3","substeps":2}
    });
    for (lag_coefficient, linear) in [(json!(0.5), true), (x.clone(), false)] {
        model["models"]["Column"]["equations"][0]["rhs"] = column(json!({
            "op":"ifelse","args":[{"op":"<=","args":["k",1]},x,
                {"op":"+","args":[x,{"op":"*","args":[lag_coefficient,lag]}]}]
        }));
        for schedule in [
            json!({"leaf":"other","alg":"ForwardEuler","dt":"step","frozen":["phys"]}),
            split.clone(),
            json!({"split_explicit":{
                "slow":"other","fast":"phys","alg":"WRF_RK3","substeps":2,
                "fast_alg":{"forward_backward":{"vertical":"explicit"}}
            }}),
        ] {
            rc["schedule"] = schedule;
            let p = plan_in_memory(
                "sweep.run.json",
                &serde_json::to_vec(&rc).unwrap(),
                &serde_json::to_vec(&model).unwrap(),
                &Options::default(),
                &AstDiffBands,
            )
            .unwrap();
            assert!(p.documents["phys"].jacobian.is_none());
            let st = &p.structures["phys"];
            assert_eq!(st.linear_in_u, linear);
            assert_eq!(st.column, Some(("lev".into(), 3, 3, vec![], vec![])));
            assert!(!st.bands.is_empty());
            assert!(st.bands.iter().all(|en| {
                en.v == "Column.x" && en.band.coef == earthsci_ast::Expr::Integer(0)
            }));
            let dofs = p.dofs();
            let x = dofs.dofs_of("Column.x").unwrap();
            let points = numeric::pattern(&dofs, &st.bands, &st.operators).unwrap();
            for row in x.clone() {
                for col in x.start..=row {
                    assert!(points.contains_key(&(row, col)), "missing ({row}, {col})");
                }
            }
        }
    }
}

#[test]
fn composed_indices_keep_their_locality_and_group_checks() {
    let reverse = |source| {
        json!({
            "op": "faq",
            "args": [],
            "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}},
            "expr": {"op": "index", "args": [source, {"op": "-", "args": [9, "i"]}]}
        })
    };
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "composed-indices"},
        "solver": {"time_span": {"start": 0, "end": 1}},
        "index_sets": {"cell": {"kind": "interval", "size": 8}},
        "models": {"M": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"], "default": 1.0},
                "reversed": {"type": "unknown", "shape": ["cell"]}
            },
            "equations": [
                {"lhs": "reversed", "rhs": reverse("u")},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": reverse("reversed")}
            ]
        }}
    });
    let mut rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "axes": {"horizontal": ["cell"]},
        "schedule": "auto",
        "step": {"dt": 1}
    });
    let model = serde_json::to_vec(&model).unwrap();
    let plan = |rc: &serde_json::Value| {
        plan_in_memory(
            "composed.run.json",
            &serde_json::to_vec(rc).unwrap(),
            &model,
            &Options::default(),
            &AstDiffBands,
        )
    };

    // The composed column index is 9 - (9 - i). Its spelling matters to
    // locality and group checks, even though its points coincide with i.
    let planned = plan(&rc).unwrap();
    assert!(planned.operators.contains_key("default_global"));

    rc["operators"] = json!({"advance": {"select": {"variables": "M.u"}}});
    rc["schedule"] = json!({
        "subcycle": {"leaf": "advance", "alg": "ForwardEuler", "dt": "step"},
        "group": ["cell"],
        "limits": [{"max": 1}]
    });
    match plan(&rc) {
        Err(PlanError::Refused(r)) => assert_eq!(r.code, SUBCYCLE_GROUP_COUPLED, "{r:?}"),
        other => panic!("expected a group coupling refusal, got {other:?}"),
    }
}

#[test]
fn argument_probe_preserves_inferred_observed_extent() {
    // Differentiating exp with respect to P requires recognizing B[1] as a
    // scalar read. B's extent is inferred when q remains a state target.
    let model = json!({
        "esm": "2.4.0",
        "metadata": {"name": "inferred-observed-extent"},
        "solver": {"time_span": {"start": 0, "end": 1}},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"M": {
            "operators": {"pick": {"params": ["X"], "body": {"op": "index", "args": ["X", "i"]}}},
            "variables": {
                "q": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                "P": {"type": "parameter", "shape": ["lev"], "default": [0.1, 0.2, 0.3]},
                "A": {"type": "unknown", "shape": ["lev"]},
                "B": {"type": "unknown"}
            },
            "equations": [
                {"lhs": "A", "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
                    "expr": {"op": "apply_operator", "args": [], "name": "pick", "bindings": {"X": "P"}}}},
                {"lhs": "B", "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
                    "expr": {"op": "index", "args": ["q", "i"]}}},
                {"lhs": {"op": "D", "args": ["q"], "wrt": "t"},
                 "rhs": {"op": "exp", "args": [{"op": "+", "args": ["A", {"op": "index", "args": ["B", 1]}]}]}}
            ]
        }}
    });
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm", "axes": {"vertical": "lev"},
        "operators": {"advance": {"select": {"variables": ["M.q"]}}},
        "schedule": {"leaf": "advance", "alg": "ForwardEuler", "dt": "step"}, "step": {"dt": 0.1}
    });
    let planned = plan_in_memory(
        "inferred-observed-extent.run.json",
        &serde_json::to_vec(&rc).unwrap(),
        &serde_json::to_vec(&model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    assert_eq!(
        planned.operator_json("advance")["locality"]["class"],
        "column"
    );
}

#[test]
fn behind_probe_preserves_column_selection_with_inferred_observed_extent() {
    // Retaining q as a state lets the probe infer B's extent. The read of
    // P stays at the same longitude through C, preserving column locality.
    assert_behind_probe_locality(None, "column");
}

#[test]
fn behind_probe_retry_counts_cross_column_filter_reads() {
    // The join pairs levels, leaving every longitude j in the filter's window.
    assert_behind_probe_locality(
        Some(json!({
            "op": "faq", "args": [], "output_idx": ["i", "k"],
            "ranges": {"i": [1, 2], "k": [1, 3], "s": [1, 3], "j": [1, 2]},
            "join": [{"on": [["k", "s"]]}],
            "expr": 1,
            "filter": {"op": ">", "args": [{"op": "index", "args": ["P", "j", "k"]}, 0]}
        })),
        "global",
    );
}

fn assert_behind_probe_locality(c_rhs: Option<Value>, locality: &str) {
    let grid = |expr| {
        json!({
            "op": "faq", "args": [], "output_idx": ["i", "k"],
            "ranges": {"i": [1, 2], "k": [1, 3]}, "expr": expr
        })
    };
    let c_rhs = c_rhs.unwrap_or_else(|| grid(json!({"op": "index", "args": ["P", "i", "k"]})));
    let model = json!({
        "esm": "2.4.0",
        "metadata": {"name": "behind-inferred-observed-extent"},
        "solver": {"time_span": {"start": 0, "end": 1}},
        "index_sets": {"lon": {"kind": "interval", "size": 2}, "lev": {"kind": "interval", "size": 3}},
        // P is data-fed: only a data-fed parameter is a behind variable (D253).
        "data_sources": {"Field": {
            "kind": "static", "source": {"url_template": "field.nc"}, "metadata": {"esio_format": "netcdf"}
        }},
        "models": {"M": {
            "operators": {"pick": {"params": ["X"], "body": {"op": "index", "args": ["X", "i", "k"]}}},
            "variables": {
                "u": {"type": "unknown", "shape": ["lon", "lev"], "default": 1.0},
                "q": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                "P": {"type": "parameter", "shape": ["lon", "lev"], "default": [[1, 2, 3], [4, 5, 6]],
                    "update": {"kind": "data", "source": "Field", "from": {"file_variable": "P"}}},
                "C": {"type": "unknown", "shape": ["lon", "lev"]},
                "A": {"type": "unknown", "shape": ["lon", "lev"]},
                "B": {"type": "unknown"}
            },
            "equations": [
                {"lhs": "C", "rhs": c_rhs},
                {"lhs": "A", "rhs": grid(json!({"op": "apply_operator", "args": [], "name": "pick", "bindings": {"X": "C"}}))},
                {"lhs": "B", "rhs": {"op": "faq", "args": [], "output_idx": ["k"], "ranges": {"k": [1, 3]},
                    "expr": {"op": "index", "args": ["q", "k"]}}},
                {"lhs": {"op": "D", "args": ["q"], "wrt": "t"}, "rhs": 0},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "exp", "args": [{"op": "+", "args": ["A", {"op": "index", "args": ["B", 1]}]}]}}
            ]
        }}
    });
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "axes": {"horizontal": ["lon"], "vertical": "lev"},
        "operators": {"advance": {"select": {"variables": ["M.u"], "locality": locality}}},
        // P is data-fed, so the automatic schedule cannot classify the
        // stiffness from its synthetic samples: the leaf names its method.
        "schedule": {"leaf": "advance", "alg": "ForwardEuler", "dt": "step"}, "step": {"dt": 0.1}
    });
    let planned = plan_in_memory(
        "behind-inferred-observed-extent.run.json",
        &serde_json::to_vec(&rc).unwrap(),
        &serde_json::to_vec(&model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    assert_eq!(
        planned.operator_json("advance")["locality"]["class"],
        locality
    );
}

#[test]
fn every_case_plans_the_same_in_memory() {
    let cases = cases();
    assert!(cases.len() > 50, "{} cases", cases.len());
    for rc_path in cases {
        let name = rc_path
            .strip_prefix(fixtures())
            .unwrap()
            .display()
            .to_string();
        let rc = std::fs::read(&rc_path).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&rc).unwrap();
        let model =
            std::fs::read(rc_path.parent().unwrap().join(v["model"].as_str().unwrap())).unwrap();
        let disk = plan(&rc_path, &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .files()
            .unwrap();
        let rc_name = rc_path.file_name().unwrap().to_str().unwrap();
        let memory = plan_in_memory(rc_name, &rc, &model, &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{name} in memory: {e}"))
            .files()
            .unwrap();
        let keys =
            |f: &std::collections::BTreeMap<String, Vec<u8>>| f.keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&disk), keys(&memory), "{name}");
        for (path, bytes) in &disk {
            assert!(memory[path] == *bytes, "{name}: {path} differs");
        }
    }
}

/// The inverse_decay fixture's run config and model, as bytes.
fn inverse_decay() -> (Vec<u8>, serde_json::Value) {
    let dir = fixtures().join("inverse_decay");
    let rc = std::fs::read(dir.join("auto.run.json")).unwrap();
    let model = serde_json::from_slice(&std::fs::read(dir.join("model.esm")).unwrap()).unwrap();
    (rc, model)
}

/// The plan's `inputs` name the run config by the name it is given.
#[test]
fn the_plan_names_the_run_config_by_its_name() {
    let (rc, model) = inverse_decay();
    let model = serde_json::to_vec(&model).unwrap();
    let files = plan_in_memory(
        "decay.run.json",
        &rc,
        &model,
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap()
    .files()
    .unwrap();
    let p: serde_json::Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    assert_eq!(p["inputs"]["run_config"]["path"], "decay.run.json");
    assert_eq!(p["inputs"]["model"]["path"], "model.esm");
}

/// A model's `solver.external` naming the run config by its name matches
/// it in memory as on disk; one naming another file does not.
#[test]
fn solver_external_names_the_run_config() {
    let (rc, mut model) = inverse_decay();
    model["solver"]["external"] = "decay.run.json".into();
    let model = serde_json::to_vec(&model).unwrap();
    let plan = |name: &str| plan_in_memory(name, &rc, &model, &Options::default(), &AstDiffBands);
    plan("decay.run.json").unwrap_or_else(|e| panic!("{e}"));
    let Err(err) = plan("other.run.json") else {
        panic!("a model whose solver.external names another file was planned");
    };
    assert!(
        err.to_string().contains("solver_external_mismatch"),
        "{err}"
    );
}

/// A run config name that is not a bare file name is refused.
#[test]
fn a_run_config_name_with_directories_is_refused() {
    let (rc, model) = inverse_decay();
    let model = serde_json::to_vec(&model).unwrap();
    for name in ["", "/run.json", "sub/run.json", "..", "."] {
        let Err(err) = plan_in_memory(name, &rc, &model, &Options::default(), &AstDiffBands) else {
            panic!("the run config name {name:?} was accepted");
        };
        assert!(
            err.to_string().contains("run_config_invalid"),
            "{name:?}: {err}"
        );
    }
}

/// A model that refers to another file is refused before EarthSciAST
/// would read it.
#[test]
fn a_model_that_refers_to_a_file_is_refused() {
    let (rc, mut model) = inverse_decay();
    model["models"]["M"]["subsystems"] = serde_json::json!({"C": {"ref": "chem.esm"}});
    let model = serde_json::to_vec(&model).unwrap();
    let Err(err) = plan_in_memory("run.json", &rc, &model, &Options::default(), &AstDiffBands)
    else {
        panic!("a model that refers to a file was planned");
    };
    let msg = err.to_string();
    assert!(msg.contains("model_load_failed"), "{msg}");
    assert!(msg.contains("chem.esm") && msg.contains("D149"), "{msg}");
}

/// A model that is not JSON is refused as a model load failure.
#[test]
fn a_model_that_does_not_load_is_refused() {
    let rc = br#"{"esm_integrator": "0.1.0", "model": "m.esm", "schedule": "auto"}"#;
    let Err(err) = plan_in_memory(
        "run.json",
        rc,
        b"not json",
        &Options::default(),
        &AstDiffBands,
    ) else {
        panic!("a model that is not JSON was planned");
    };
    assert!(err.to_string().contains("model_load_failed"), "{err}");
}

#[test]
fn unicode_band_coefficient_names_preserve_linearity() {
    let rc = json!({
        "esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"runoff":{"select":{"components":"Runoff"}}},
        "schedule":{"leaf":"runoff","alg":"auto"},
        "step":{"dt":0.1}
    });
    // The first coefficient used to split a UTF-8 character. The last
    // two use a declared variable whose name looks like an intermediate.
    for (state, coefficient, linear) in [
        ("h", "ηℓ_ω_s", true),
        ("_du_η_1", "_du_η_1", false),
        ("η", "_du_η_1", true),
    ] {
        let mut variables = json!({(state): {"type":"unknown","default":1.0}});
        if state != coefficient {
            variables[coefficient] = json!({"type":"parameter","default":0.5});
        }
        let model = json!({
            "esm":"1.3.0","metadata":{"name":"non-ascii"},
            "solver":{"time_span":{"start":0,"end":1}},
            "models":{"Runoff":{
                "variables":variables,
                "equations":[{"lhs":{"op":"D","args":[state],"wrt":"t"},
                              "rhs":{"op":"*","args":[{"op":"-","args":[coefficient]},state]}}]
            }}
        });
        let planned = plan_in_memory(
            "runoff.run.json",
            &serde_json::to_vec(&rc).unwrap(),
            &serde_json::to_vec(&model).unwrap(),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        assert_eq!(planned.structures["runoff"].linear_in_u, linear, "{state}");
    }
}
