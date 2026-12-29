//! Kept observeds (spec/plan.md §6.12, D250) with the `xla` compiler and the
//! whole-step XLA backend (`xla_step`, spec/operator-interface.md §8.7).
//!
//! A model whose two leaves read the parameter observeds `P.k` and `P.m`:
//! planned with the pass and without it, loaded with the `xla` compiler,
//! and run on the host and on `xla_step`. Every run gives the bits of the
//! host run of the plan without the pass (under `XLA_FLAGS=
//! --xla_cpu_max_isa=AVX`; otherwise within [`REL_BOUND`], as XLA:CPU
//! contracts into fused multiply-adds). Plans go to
//! `$CARGO_TARGET_TMPDIR/xla_kept`.
#![cfg(feature = "xla")]

use earthsci_ast::Compiler;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::xla_step::{host_replays, StepBackend};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

const REL_BOUND: f64 = 1e-11;

fn strict() -> bool {
    std::env::var("XLA_FLAGS").is_ok_and(|f| {
        f.split_whitespace()
            .any(|a| a == "--xla_cpu_max_isa=AVX" || a.starts_with("--xla_cpu_max_isa=SSE"))
    })
}

fn model() -> Value {
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let d = |x: &str| json!({"op": "D", "args": [x], "wrt": "t"});
    json!({
        "esm": "1.3.0",
        "metadata": {"name": "xla_kept"},
        "models": {
            "P": {
                "variables": {
                    "a": {"type": "parameter", "default": 0.3},
                    "b": {"type": "parameter", "default": 2.0},
                    "c": {"type": "parameter", "default": 0.1},
                    "k": {"type": "unknown"},
                    "m": {"type": "unknown"}
                },
                "equations": [
                    {"lhs": "k", "rhs": op("*", vec![op("exp", vec![json!("a")]), json!("b")])},
                    {"lhs": "m", "rhs": op("+", vec![json!("k"), op("sqrt", vec![json!("c")])])}
                ]
            },
            "U": {
                "variables": {"u": {"type": "unknown", "default": 1.0}},
                "equations": [{"lhs": d("u"), "rhs": op("-", vec![op("*", vec![json!("P.m"), json!("u")])])}]
            },
            "V": {
                "variables": {"v": {"type": "unknown", "default": 1.0}},
                "equations": [{"lhs": d("v"), "rhs": op("-", vec![json!("P.k"), op("*", vec![json!("P.m"), json!("v")])])}]
            }
        },
        "solver": {"time_span": {"start": 0, "end": 1}}
    })
}

/// Plans the model with the pass on or off (`backend` in the run config or
/// not) and loads it with `compiler`.
fn load(id: &str, kept: bool, backend: bool, compiler: Compiler) -> (RunSpec<f64>, Value) {
    load_model(id, &model(), kept, backend, compiler, "")
}

fn load_model(
    id: &str,
    model: &Value,
    kept: bool,
    backend: bool,
    compiler: Compiler,
    passes: &str,
) -> (RunSpec<f64>, Value) {
    // A leaf over arrayed states would step each cell alone (lanes), which
    // the whole-step backend does not lower: it steps them together.
    let arrayed = model["models"]["U"]["variables"]["u"]
        .get("shape")
        .is_some();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("xla_kept")
        .join(id);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("model.esm");
    std::fs::write(&model_path, serde_json::to_vec(model).unwrap()).unwrap();
    let mut rc = json!({
        "esm_integrator": earthsci_integrator::SPEC_VERSION,
        "model": "model.esm",
        "operators": {"du": {"select": {"components": "U"}}, "dv": {"select": {"components": "V"}}},
        "step": {"dt": 0.125},
        "schedule": {"sequence": [
            {"leaf": "du", "alg": "ForwardEuler", "dt": "step"},
            {"leaf": "dv", "alg": "ForwardEuler", "dt": "step"}
        ]},
        "passes": {"kept_observeds": kept}
    });
    if backend {
        rc["backend"] = json!("xla_step");
    }
    if arrayed {
        for leaf in rc["schedule"]["sequence"].as_array_mut().unwrap() {
            leaf["control"] = json!({"dt_scope": "global"});
        }
    }
    let rc_path = dir.join("case.run.json");
    std::fs::write(&rc_path, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    let plan_dir = dir.join("plan");
    plan(&rc_path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap_or_else(|e| panic!("planning {id}: {e}"));
    let pj: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    let data = DataOptions {
        model: Some(model_path),
        cache_dir: Some(dir.join("esio-cache")),
        compiler: Some(compiler),
        passes: earthsci_integrator::passes::parse_switches(passes, compiler).unwrap(),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap_or_else(|e| panic!("{id}: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, (0.0, 1.0), None)
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    (spec, pj)
}

#[cfg(feature = "esio")]
#[test]
fn xla_step_with_kept_and_static_forcing() {
    let scale = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys/data/data_decay/scale.nc")
        .canonicalize()
        .unwrap();
    let mut model = model();
    model["index_sets"] = json!({"x": {"kind": "interval", "size": 3}});
    model["data_sources"] = json!({"Scale": {
        "kind": "static",
        "source": {"url_template": scale},
        "metadata": {"esio_format": "netcdf"}
    }});
    model["models"]["U"]["variables"]["s"] = json!({
        "type": "parameter", "shape": ["x"], "default": 1.0,
        "update": {"kind": "data", "source": "Scale", "from": {"file_variable": "S"}}
    });
    let rhs = &mut model["models"]["U"]["equations"][0]["rhs"];
    *rhs = json!({"op": "+", "args": [rhs.take(), {"op": "index", "args": ["s", 2]}]});

    let (mut plain, _) = load_model("static.plain", &model, false, true, Compiler::Xla, "");
    let (mut kept, pj) = load_model("static.kept", &model, true, true, Compiler::Xla, "");
    assert_eq!(pj["kept"], json!(["P.k", "P.m"]));
    assert_eq!(pj["forcing"]["U.s"]["source"], "Scale");
    let p = kept.problem.p.clone();
    let replays = host_replays();
    let r = run(&mut plain, StepBackend::XlaStep, &p).unwrap();
    let a = run(&mut kept, StepBackend::XlaStep, &p).unwrap();
    assert_eq!(host_replays(), replays, "a call was replayed on the host");
    same("xla_step with static forcing", &r, &a, true);
}

/// `U.w` over `x` is `rhs`, which reads the supplied field `U.s`; the XLA
/// run gives the native run's result, whichever branch is taken.
#[cfg(feature = "esio")]
fn reads_a_supplied_field(id: &str, rhs: Value) {
    let scale = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys/data/data_decay/scale.nc")
        .canonicalize()
        .unwrap();
    let mut model = model();
    model["index_sets"] = json!({"x": {"kind": "interval", "size": 3}});
    model["data_sources"] = json!({"Scale": {
        "kind": "static",
        "source": {"url_template": scale},
        "metadata": {"esio_format": "netcdf"}
    }});
    let u = &mut model["models"]["U"];
    u["variables"]["s"] = json!({
        "type": "parameter", "shape": ["x"], "default": 2.0,
        "update": {"kind": "data", "source": "Scale", "from": {"file_variable": "S"}}
    });
    u["variables"]["w"] = json!({"type": "unknown", "shape": ["x"]});
    u["equations"][0]["rhs"] = json!({"op": "-", "args": [{"op": "index", "args": ["w", 3]}]});
    let equations = u["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "w", "rhs": rhs}));

    let load = |name: &str, c| load_model(&format!("{id}.{name}"), &model, false, false, c, "").0;
    let mut native = load("native", Compiler::Native);
    let mut xla = load("xla", Compiler::Xla);
    for p in param_sets(&native) {
        let r = run(&mut native, StepBackend::Host, &p).unwrap();
        let a = run(&mut xla, StepBackend::Host, &p).unwrap();
        same(id, &r, &a, true);
    }
}

/// A sweep along an axis starts from the field, as a column's surface value.
#[cfg(feature = "esio")]
#[test]
fn a_sweep_starts_from_a_supplied_field() {
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let before = op(
        "index",
        vec![json!("w"), op("-", vec![json!("i"), json!(1)])],
    );
    let body = op(
        "ifelse",
        vec![
            op("<=", vec![json!("i"), json!(1)]),
            op("index", vec![json!("s"), json!("i")]),
            op("+", vec![op("*", vec![json!(0.5), before]), json!("u")]),
        ],
    );
    let sweep = json!({"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "x"}}, "expr": body});
    reads_a_supplied_field("sweep", sweep);
}

/// One condition for the whole axis chooses between two forms of the field.
#[cfg(feature = "esio")]
#[test]
fn a_choice_for_the_whole_axis_reads_a_supplied_field() {
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let scaled = op("*", vec![json!("s"), op("+", vec![json!(1), json!("u")])]);
    let plain = op(">", vec![json!("P.a"), json!(0.5)]);
    reads_a_supplied_field("choice", op("ifelse", vec![plain, json!("s"), scaled]));
}

fn run(
    spec: &mut RunSpec<f64>,
    backend: StepBackend,
    p: &[f64],
) -> Result<ForwardRun<f64>, String> {
    spec.backend = backend;
    let u0 = spec.u0();
    spec.forward(&u0, p).map_err(|e| e.to_string())
}

/// `a` against the reference `r`: bitwise, or within [`REL_BOUND`] when
/// `fma` (an `xla_step` run outside [`strict`]).
fn same(id: &str, r: &ForwardRun<f64>, a: &ForwardRun<f64>, fma: bool) {
    assert_eq!(r.outputs.len(), a.outputs.len(), "{id}: outputs");
    let mut rel = 0.0f64;
    let mut bitwise = true;
    for ((tr, xr), (ta, xa)) in r.outputs.iter().zip(&a.outputs) {
        assert_eq!(tr.to_bits(), ta.to_bits(), "{id}: output times");
        for (x, y) in xr.iter().zip(xa) {
            bitwise &= x.to_bits() == y.to_bits();
            rel = rel.max((x - y).abs() / x.abs().max(y.abs()).max(1.0));
        }
    }
    eprintln!("{id}: bitwise {bitwise}, rel {rel:.1e}");
    if fma && !strict() {
        assert!(rel <= REL_BOUND, "{id}: differs by {rel:e}");
    } else {
        assert!(bitwise, "{id}: differs (rel {rel:e})");
    }
}

/// With the run's parameters and with others: the kept values follow them.
fn param_sets(spec: &RunSpec<f64>) -> Vec<Vec<f64>> {
    let mut other = spec.problem.p.clone();
    for (name, v) in [("P.a", 0.7), ("P.c", 0.25)] {
        let i = spec
            .problem
            .param_names
            .iter()
            .position(|n| n == name)
            .unwrap();
        other[i] = v;
    }
    vec![spec.problem.p.clone(), other]
}

/// The per-document `xla` compiler on the host: the plan with kept
/// observeds gives the bits of the plan without them.
#[test]
fn xla_compiler_with_kept_observeds() {
    let (mut kept, pj) = load("compiler.kept", true, false, Compiler::Xla);
    assert_eq!(pj["kept"], json!(["P.k", "P.m"]));
    let (mut plain, pu) = load("compiler.plain", false, false, Compiler::Xla);
    assert!(pu.get("kept").is_none());
    for p in param_sets(&kept) {
        let r = run(&mut plain, StepBackend::Host, &p).unwrap();
        let a = run(&mut kept, StepBackend::Host, &p).unwrap_or_else(|e| panic!("host, kept: {e}"));
        same("xla compiler", &r, &a, false);
    }
}

/// The whole-step lowering of a plan with kept observeds, planned with
/// `backend: xla_step` and without it.
#[test]
fn xla_step_with_kept_observeds() {
    let (mut plain, _) = load("step.plain", false, false, Compiler::Xla);
    for backend in [false, true] {
        let (mut kept, pj) = load(
            &format!("step.kept.{backend}"),
            true,
            backend,
            Compiler::Xla,
        );
        assert_eq!(pj["kept"], json!(["P.k", "P.m"]), "backend key {backend}");
        for p in param_sets(&kept) {
            let r = run(&mut plain, StepBackend::Host, &p).unwrap();
            let replays = host_replays();
            let a = run(&mut kept, StepBackend::XlaStep, &p)
                .unwrap_or_else(|e| panic!("xla_step, kept, backend key {backend}: {e}"));
            assert_eq!(host_replays(), replays, "a call was replayed on the host");
            same("xla_step", &r, &a, true);
        }
    }
}

/// The model with the kept observeds `P.k` and `P.m` over `x` by `y`: a
/// whole-step program that stores its boxes row-major (`state_layout=off`)
/// reads them row-major from the kept document's column-major output.
fn model_2d() -> Value {
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let d = |x: &str| json!({"op": "D", "args": [x], "wrt": "t"});
    json!({
        "esm": "1.3.0",
        "metadata": {"name": "xla_kept_2d"},
        "index_sets": {"x": {"kind": "interval", "size": 3}, "y": {"kind": "interval", "size": 2}},
        "models": {
            "P": {
                "variables": {
                    "a": {"type": "parameter", "shape": ["x", "y"],
                          "default": [[0.3, 0.1], [0.7, 0.2], [0.05, 0.9]]},
                    "b": {"type": "parameter", "default": 2.0},
                    "c": {"type": "parameter", "default": 0.1},
                    "k": {"type": "unknown", "shape": ["x", "y"]},
                    "m": {"type": "unknown", "shape": ["x", "y"]}
                },
                "equations": [
                    {"lhs": "k", "rhs": op("*", vec![op("exp", vec![json!("a")]), json!("b")])},
                    {"lhs": "m", "rhs": op("+", vec![json!("k"), op("sqrt", vec![json!("c")])])}
                ]
            },
            "U": {
                "variables": {"u": {"type": "unknown", "shape": ["x", "y"],
                                    "default": [[1.0, 0.5], [2.0, 1.5], [0.25, 3.0]]}},
                "equations": [{"lhs": d("u"), "rhs": op("-", vec![op("*", vec![json!("P.m"), json!("u")])])}]
            },
            "V": {
                "variables": {"v": {"type": "unknown", "shape": ["x", "y"],
                                    "default": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}},
                "equations": [{"lhs": d("v"), "rhs": op("-", vec![json!("P.k"), op("*", vec![json!("P.m"), json!("v")])])}]
            }
        },
        "solver": {"time_span": {"start": 0, "end": 1}}
    })
}

/// Kept observeds over two non-unit axes on the whole-step backend, with
/// `state_layout` on and off: each run gives the values of the whole-step run
/// of the plan without kept observeds, which computes them in each leaf's own
/// program, so the kept values reach each cell.
#[test]
fn xla_step_reads_2d_kept_observeds_with_state_layout_off() {
    let model = model_2d();
    let (mut plain, _) = load_model("2d.plain", &model, false, true, Compiler::Xla, "");
    let mut runs = Vec::new();
    for passes in ["", "state_layout=off"] {
        let id = format!(
            "2d.kept.{}",
            if passes.is_empty() { "default" } else { "off" }
        );
        let (mut kept, pj) = load_model(&id, &model, true, true, Compiler::Xla, passes);
        assert_eq!(pj["kept"], json!(["P.k", "P.m"]));
        let mut these = Vec::new();
        let mut other = kept.problem.p.clone();
        let c = kept
            .problem
            .param_names
            .iter()
            .position(|n| n == "P.c")
            .unwrap();
        other[c] = 0.25;
        for p in [kept.problem.p.clone(), other] {
            let r = run(&mut plain, StepBackend::XlaStep, &p).unwrap();
            let replays = host_replays();
            let a = run(&mut kept, StepBackend::XlaStep, &p)
                .unwrap_or_else(|e| panic!("xla_step, {id}: {e}"));
            assert_eq!(host_replays(), replays, "a call was replayed on the host");
            same(&id, &r, &a, true);
            these.push(a);
        }
        runs.push(these);
    }
    // The pass changes where the values are stored, never the values.
    for (on, off) in runs[0].iter().zip(&runs[1]) {
        same("state_layout on and off", on, off, false);
    }
}

#[test]
fn xla_step_with_row_major_kept_observed() {
    let mut model = model();
    model["index_sets"] = json!({
        "x": {"kind": "interval", "size": 2},
        "y": {"kind": "interval", "size": 3}
    });
    model["models"]["P"]["variables"]["a"] = json!({
        "type": "parameter", "shape": ["x", "y"],
        "default": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    });
    model["models"]["P"]["variables"]["k"]["shape"] = json!(["x", "y"]);
    model["models"]["P"]["equations"][0]["rhs"] = json!({
        "op": "faq", "args": [], "output_idx": ["i", "j"],
        "ranges": {"i": {"from": "x"}, "j": {"from": "y"}},
        "expr": {"op": "exp", "args": [{"op": "index", "args": ["a", "i", "j"]}]}
    });
    model["models"]["P"]["equations"][1]["rhs"]["args"][0] =
        json!({"op": "index", "args": ["k", 2, 1]});
    model["models"]["V"]["equations"][0]["rhs"]["args"][0] =
        json!({"op": "index", "args": ["P.k", 1, 3]});

    let (mut plain, _) = load_model("row_major.plain", &model, false, false, Compiler::Xla, "");
    let (mut kept, pj) = load_model(
        "row_major.kept",
        &model,
        true,
        true,
        Compiler::Xla,
        "state_layout=off",
    );
    assert_eq!(pj["kept"], json!(["P.k", "P.m"]));
    let p = kept.problem.p.clone();
    let expected = run(&mut plain, StepBackend::Host, &p).unwrap();
    let replays = host_replays();
    let actual = run(&mut kept, StepBackend::XlaStep, &p).unwrap();
    assert_eq!(host_replays(), replays, "a call was replayed on the host");
    same("row-major kept observed", &expected, &actual, true);
}
