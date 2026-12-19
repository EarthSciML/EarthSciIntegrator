//! Whole-step XLA, milestone M2 (`xla_step`): `split_explicit` nodes and
//! plan maps lowered into the step program, against the schedule
//! interpreter on the same plan built with the same (`xla`) compiler.
//!
//! The cases:
//!
//! - the column toy (spec/toy-problems.md §1.12, an acoustic-like split:
//!   the column diffusion fast, the stencil advection and the exchange
//!   slow or frozen), with forward fast steps and with linearized θ-steps
//!   over the column's block reduction, `frozen`, `frozen_first` and
//!   `finish_last` operators;
//! - the split-lag scalars of `split_explicit_runtime.rs` with held (D176),
//!   lagged and carried (D177) inputs, and with a scalar operator and its
//!   averaged inputs (D178);
//! - toy_source_decay_map (§1.6): a leaf then a plan map with `bind_dt`.
//!
//! Each is planned with the Rust planner, `"backend": "xla_step"` in its
//! run config, loaded with `DataOptions::compiler = xla`, and run on both
//! backends. Under `XLA_FLAGS=--xla_cpu_max_isa=AVX` the outputs are
//! bitwise the host's; otherwise within [`REL_BOUND`] (XLA:CPU contracts
//! `a + c·b` into fused multiply-adds). Plans go to
//! `$CARGO_TARGET_TMPDIR/xla_step_m2`.
#![cfg(feature = "xla")]

use earthsci_ast::{Compiler, PassSwitches};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::xla_step::{
    compile, host_replays, needed_samples, plan_steps, run_host, set_split_layout_probe,
    set_theta_call_work, StepBackend, StepKind,
};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn work() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("xla_step_m2")
}

/// Plans the run config `rc` (its model written beside it as `model.esm`
/// when given) and loads it with the `xla` compiler.
fn load(id: &str, mut rc: Value, model: Option<&Value>, tspan: (f64, f64)) -> RunSpec<f64> {
    let dir = work().join(id);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if let Some(m) = model {
        std::fs::write(dir.join("model.esm"), serde_json::to_vec(m).unwrap()).unwrap();
        rc["model"] = json!("model.esm");
    }
    rc["backend"] = json!("xla_step");
    let rc_path = dir.join("case.run.json");
    std::fs::write(&rc_path, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    let plan_dir = dir.join("plan");
    let options = Options {
        time: Some(json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rc_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap_or_else(|e| panic!("planning {id}: {e}"));
    load_compiled(id, &plan_dir, tspan, PassSwitches::default())
}

fn load_compiled(
    id: &str,
    plan_dir: &Path,
    tspan: (f64, f64),
    passes: PassSwitches,
) -> RunSpec<f64> {
    let data = DataOptions {
        compiler: Some(Compiler::Xla),
        passes,
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(plan_dir, &data).unwrap_or_else(|e| panic!("{id}: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, tspan, None)
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(
        spec.backend,
        StepBackend::XlaStep,
        "{id}: the run config's backend"
    );
    spec
}

fn run(spec: &mut RunSpec<f64>, backend: StepBackend) -> Result<ForwardRun<f64>, String> {
    let planned = spec.backend;
    spec.backend = backend;
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let out = spec.forward(&u0, &p).map_err(|e| e.to_string());
    spec.backend = planned;
    out
}

fn strict() -> bool {
    std::env::var("XLA_FLAGS").is_ok_and(|f| {
        f.split_whitespace()
            .any(|a| a == "--xla_cpu_max_isa=AVX" || a.starts_with("--xla_cpu_max_isa=SSE"))
    })
}

/// With fused multiply-adds, the largest `|a − b| / max(|a|, |b|, 1)`
/// between host and xla_step outputs these cases allow.
const REL_BOUND: f64 = 1e-11;

/// Host and xla_step on one spec: equal statistics, no host replay, and
/// outputs bitwise equal under [`strict`] or within [`REL_BOUND`]; the
/// host replay path ([`run_host`]) is the interpreter's.
fn check(id: &str, mut spec: RunSpec<f64>) {
    let host = run(&mut spec, StepBackend::Host).unwrap_or_else(|e| panic!("{id}: host: {e}"));
    let replays = host_replays();
    let xla =
        run(&mut spec, StepBackend::XlaStep).unwrap_or_else(|e| panic!("{id}: xla_step: {e}"));
    assert_eq!(
        host_replays(),
        replays,
        "{id}: a call was replayed on the host"
    );
    assert_eq!(host.outputs.len(), xla.outputs.len(), "{id}: outputs");
    let mut bitwise = true;
    let mut rel = 0.0f64;
    for ((ta, a), (tb, b)) in host.outputs.iter().zip(&xla.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits(), "{id}: output times");
        for (x, y) in a.iter().zip(b) {
            bitwise &= x.to_bits() == y.to_bits();
            rel = rel.max((x - y).abs() / x.abs().max(y.abs()).max(1.0));
        }
    }
    eprintln!(
        "{id}: {} outputs, {} rhs calls; bitwise {bitwise}, rel {rel:.1e}",
        host.outputs.len(),
        host.rhs_calls
    );
    assert_eq!(host.rhs_calls, xla.rhs_calls, "{id}: rhs calls");
    if strict() {
        assert!(
            bitwise,
            "{id}: xla_step differs from the host (rel {rel:e})"
        );
    } else {
        assert!(
            rel <= REL_BOUND,
            "{id}: xla_step differs from the host by {rel:e}"
        );
    }
    let last = &host.outputs.last().unwrap().1;
    assert!(
        last.iter().zip(&host.outputs[0].1).any(|(a, b)| a != b),
        "{id}: the run changed nothing"
    );
    // The host replay of the whole run is the interpreter's.
    let plan = plan_steps(&spec).unwrap();
    let mut u = spec.u0();
    let p = spec.problem.p.clone();
    run_host(&spec, &plan, &plan.steps, &mut u, &p).unwrap();
    assert!(
        u.iter().zip(last).all(|(a, b)| a.to_bits() == b.to_bits()),
        "{id}: the host replay differs from the schedule interpreter"
    );
}

// ---------------------------------------------------------------------------
// The column toy.
// ---------------------------------------------------------------------------

fn column_model() -> Value {
    let path = repo().join("tests/conformance/plans/fixtures/toy_column_imex/model.esm");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A split of the column toy: `fast` the column diffusion, the rest of the
/// node from `node`.
fn column_rc(node: Value) -> Value {
    json!({
        "esm_integrator": earthsci_integrator::SPEC_VERSION,
        "axes": {"horizontal": ["x"], "vertical": "lev"},
        "operators": {
            "vertical": {"select": {"locality": "column"}},
            "horizontal": {"select": {"locality": "stencil"}},
            "chemistry": {"select": {"locality": "pointwise"}}
        },
        "step": {"dt": 0.05},
        "schedule": {"split_explicit": node},
    })
}

fn fast_alg(vertical: &str) -> Value {
    if vertical == "implicit" {
        json!({"forward_backward": {"vertical": "implicit", "epssm": 0.1, "implicit_solve": "linearized"}})
    } else {
        json!({"forward_backward": {"vertical": vertical}})
    }
}

/// Forward fast steps of the column diffusion: no solve.
#[test]
fn column_split_forward() {
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 4, "fast_alg": fast_alg("explicit")});
    let spec = load(
        "column.forward",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.5),
    );
    check("column.forward", spec);
}

/// Linearized θ-steps of the column diffusion, each a block system per
/// column factored and solved in XLA with the leaf's block reduction.
#[test]
fn column_split_theta() {
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 6, "fast_alg": fast_alg("implicit")});
    let spec = load(
        "column.theta",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.5),
    );
    let plan = plan_steps(&spec).unwrap();
    assert!(plan
        .steps
        .iter()
        .all(|s| matches!(s.kind, StepKind::Split { .. })));
    let leaf = &spec.schedule.splits[0].fast[0];
    assert!(
        leaf.block_reduction.is_some(),
        "the fast leaf's block reduction"
    );
    check("column.theta", spec);
}

#[test]
fn column_split_theta_with_row_major_held_forcing() {
    let mut model = column_model();
    // Vary the held coefficient along both axes so a misplaced value
    // changes the Jacobian and the fast implicit step.
    model["models"]["Col"]["variables"]["kz_held"] =
        json!({"type": "unknown", "shape": ["x", "lev"]});
    let equations = model["models"]["Col"]["equations"].as_array_mut().unwrap();
    for value in equations[0]["rhs"]["args"][0]["values"]
        .as_array_mut()
        .unwrap()
    {
        // The read of B gives the full Jacobian a column outside the fast
        // operator's writes, so the planner emits an own-state split Jacobian.
        value["expr"]["args"][0] = json!({"op": "+", "args": [
            {"op": "index", "args": ["Col.kz_held", "i", "k"]},
            {"op": "index", "args": ["Col.B", "i", "k"]}
        ]});
    }
    equations.push(json!({"lhs": "kz_held", "rhs": {
        "op": "faq", "args": [], "output_idx": ["i", "k"],
        "ranges": {"i": {"from": "x"}, "k": {"from": "lev"}},
        "expr": {"op": "+", "args": ["Col.kz", "i", {"op":"*", "args":[2, "k"]}]}
    }}));
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 4, "fast_alg": fast_alg("implicit"),
        "hold": ["Col.kz_held"]});
    let id = "column.held_row_major";
    let tspan = (0.0, 0.1);
    let default = load(id, column_rc(node), Some(&model), tspan);
    let plan_dir = work().join(id).join("plan");
    assert!(plan_dir
        .join("derived/vertical.split_jacobian.esm")
        .is_file());
    check(id, default);
    let switches = PassSwitches::parse("state_layout=off").unwrap();
    let spec = load_compiled(id, &plan_dir, tspan, switches);
    check(id, spec);
}

/// A θ-step the host would solve differently raises the program's fault
/// (D203), and its call is replayed on the host: the run's result is the
/// host's. Anti-diffusion with `kz = −σ(1 − 1e-10)`, `σ = 1/(τθ)` at the
/// second and third stages' substep `τ = Δt/6`, makes a boundary pivot of
/// `σI − J` about `σ·1e-10` beside an entry of about `σ`: a multiplier near
/// 1e10, past the block reduction's `MULTIPLIER` (1e8), which the host's
/// reduction refuses and then solves with pivoted LU.
#[test]
fn theta_step_fault_is_replayed_on_the_host() {
    let dt = 0.05;
    let sigma = 1.0 / ((dt / 6.0) * 0.55);
    let mut model = column_model();
    model["models"]["Col"]["variables"]["kz"]["default"] = json!(-sigma * (1.0 - 1e-10));
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 6, "fast_alg": fast_alg("implicit")});
    let mut spec = load(
        "column.theta_fault",
        column_rc(node),
        Some(&model),
        (0.0, dt),
    );
    let host = run(&mut spec, StepBackend::Host).unwrap_or_else(|e| panic!("host: {e}"));
    let before = host_replays();
    let xla = run(&mut spec, StepBackend::XlaStep).unwrap_or_else(|e| panic!("xla_step: {e}"));
    assert!(
        host_replays() > before,
        "the θ-step's check raised no fault"
    );
    assert_eq!(host.outputs.len(), xla.outputs.len());
    for ((ta, a), (tb, b)) in host.outputs.iter().zip(&xla.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits());
        assert!(a.iter().all(|x| x.is_finite()));
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "at t = {ta}: the replayed run is not the host's"
        );
    }
}

/// The frozen sum (D145), the first stage's frozen tendency (D186) and the
/// last stage's finishing increment (D183) around θ-steps.
#[test]
fn column_split_frozen_and_finish() {
    let node = json!({"slow": "horizontal", "fast": ["vertical"], "frozen": ["chemistry"],
        "alg": "WRF_RK3", "substeps": 4, "fast_alg": fast_alg("implicit")});
    let spec = load(
        "column.frozen",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.5),
    );
    check("column.frozen", spec);
    let node = json!({"slow": "horizontal", "fast": ["vertical"], "frozen_first": "chemistry",
        "alg": "WRF_RK3", "substeps": 4, "fast_alg": fast_alg("implicit")});
    let spec = load(
        "column.frozen_first",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.5),
    );
    check("column.frozen_first", spec);
    let node = json!({"slow": "horizontal", "fast": ["vertical"], "finish_last": "chemistry",
        "alg": "WRF_RK3", "substeps": 4, "fast_alg": fast_alg("implicit")});
    let spec = load(
        "column.finish_last",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.5),
    );
    check("column.finish_last", spec);
}

// ---------------------------------------------------------------------------
// The split-lag scalars (split_explicit_runtime.rs).
// ---------------------------------------------------------------------------

/// `planned_lag_case` of split_explicit_runtime.rs, with forward fast
/// steps: `u_t = −w (pe + sd (pe − pm1)) − ed rc`, `p_t = w u − cc p`,
/// `q_t = −k q + g p`, `cc = c (1 + a q + b p²)`, `pe = cc p`, `pm1 = pe`,
/// `rc = w u`.
fn lag_case(hold: Value, lag: Value, carry: Value, ed: f64) -> (Value, Value) {
    let (w, c, k, g, a, b, sd) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6, 0.35);
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: Value, y: Value| json!({"op":"*","args":[x,y]});
    let add = |x: Value, y: Value| json!({"op":"+","args":[x,y]});
    let sub = |x: Value, y: Value| json!({"op":"-","args":[x,y]});
    let mut ut = mul(
        json!(-w),
        add(
            json!("Fp.pe"),
            mul(json!(sd), sub(json!("Fp.pe"), json!("Fp.pm1"))),
        ),
    );
    if ed != 0.0 {
        ut = sub(ut, mul(json!(ed), json!("Fp.rc")));
    }
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-lag"},
        "solver":{"time_span":{"start":0,"end":0.6}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":ut}]},
            "Fp":{"variables":{"p":var(0.5),"cc":{"type":"unknown"},"pe":{"type":"unknown"},"pm1":{"type":"unknown"},"rc":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":add(mul(json!(w), json!("Fu.u")), mul(json!(-1.0), mul(json!("cc"), json!("p"))))},
                {"lhs":"cc","rhs":mul(json!(c), add(json!(1.0), add(mul(json!(a), json!("S.q")), mul(json!(b), mul(json!("p"), json!("p"))))))},
                {"lhs":"pe","rhs":mul(json!("cc"), json!("p"))},
                {"lhs":"pm1","rhs":json!("pe")},
                {"lhs":"rc","rhs":mul(json!(w), json!("Fu.u"))}]},
            "S":{"variables":{"q":var(2.0),"qq":{"type":"unknown"}},"equations":[
                {"lhs":dx("q"),"rhs":add(mul(json!(-k), json!("qq")), mul(json!(g), json!("Fp.p")))},
                {"lhs":"qq","rhs":json!("q")}]}
        }
    });
    let mut body = json!({"slow":"s","fast":["fu","fp"],"alg":"WRF_RK3","substeps":4,
        "fast_alg": fast_alg("explicit")});
    for (key, v) in [("hold", hold), ("lag", lag), ("carry", carry)] {
        if !v.is_null() {
            body[key] = v;
        }
    }
    let rc = json!({"esm_integrator":"0.1.0",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"Fp"}},
                     "s":{"select":{"components":"S"}}},
        "schedule":{"split_explicit":body},
        "step":{"dt":0.1}});
    (rc, model)
}

/// Held inputs taken at each stage's predictor (D176).
#[test]
fn split_hold() {
    let (rc, model) = lag_case(json!(["Fp.cc"]), Value::Null, Value::Null, 0.0);
    check("lag.hold", load("lag.hold", rc, Some(&model), (0.0, 0.6)));
}

/// Lagged (D177) inputs, a substep late, and carried ones from the step's
/// previous substep end.
#[test]
fn split_lag_and_carry() {
    let (rc, model) = lag_case(json!(["Fp.cc"]), json!(["Fp.pm1"]), Value::Null, 0.0);
    check("lag.lag", load("lag.lag", rc, Some(&model), (0.0, 0.6)));
    let (rc, model) = lag_case(json!(["Fp.cc"]), json!(["Fp.pm1"]), json!(["Fp.rc"]), 0.8);
    check("lag.carry", load("lag.carry", rc, Some(&model), (0.0, 0.6)));
}

/// A scalar operator with its averaged input at its mean over the
/// substeps (D178).
#[test]
fn split_scalar_average() {
    let (rc, model) = scalar_case();
    check(
        "lag.scalar",
        load("lag.scalar", rc, Some(&model), (0.0, 0.6)),
    );
}

/// [`lag_case`] with a scalar operator whose input is averaged.
fn scalar_case() -> (Value, Value) {
    let (mut rc, mut model) = lag_case(json!(["Fp.cc"]), Value::Null, Value::Null, 0.0);
    model["models"]["Fu"]["variables"]["uf"] = json!({"type": "unknown"});
    model["models"]["Fu"]["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"lhs": "uf", "rhs": "u"}));
    model["models"]["T"] = json!({
        "variables": {"c": {"type": "unknown", "default": 1.5}},
        "equations": [{"lhs": {"op": "D", "args": ["c"], "wrt": "t"},
            "rhs": {"op": "*", "args": [-0.9, {"op": "*", "args": [
                {"op": "abs", "args": ["Fu.uf"]}, "c"]}]}}]
    });
    rc["operators"]["sc"] = json!({"select": {"components": "T"}});
    rc["schedule"]["split_explicit"]["scalar"] = json!("sc");
    rc["schedule"]["split_explicit"]["average"] = json!(["Fu.uf"]);
    (rc, model)
}

/// The substep loop's layout changes no result: every fast leaf in one
/// group (so a leaf updates part of its group's vector), every document
/// reading the assembled full state instead of its slots, and a θ-step's
/// Jacobian layers gathered from its assembled output. The switches are
/// per thread, so tests running meanwhile do not see them.
#[test]
fn split_layout_probes() {
    for bits in [1u8, 2, 3, 4] {
        set_split_layout_probe(bits);
        let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
            "alg": "WRF_RK3", "substeps": 6, "fast_alg": fast_alg("implicit")});
        let id = format!("probe{bits}.theta");
        check(
            &id,
            load(&id, column_rc(node), Some(&column_model()), (0.0, 0.5)),
        );
        let (rc, model) = lag_case(json!(["Fp.cc"]), json!(["Fp.pm1"]), json!(["Fp.rc"]), 0.8);
        let id = format!("probe{bits}.carry");
        check(&id, load(&id, rc, Some(&model), (0.0, 0.6)));
        let (rc, model) = scalar_case();
        let id = format!("probe{bits}.scalar");
        check(&id, load(&id, rc, Some(&model), (0.0, 0.6)));
    }
    set_split_layout_probe(0);
}

/// The θ-step's elimination one pivot per call and in one call: the
/// grouping changes no result. The override is per thread, so tests
/// running meanwhile do not see it.
#[test]
fn theta_call_grouping() {
    for work in [1usize, usize::MAX] {
        set_theta_call_work(work);
        let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
            "alg": "WRF_RK3", "substeps": 6, "fast_alg": fast_alg("implicit")});
        let id = format!("work{}.theta", if work == 1 { "1" } else { "max" });
        check(
            &id,
            load(&id, column_rc(node), Some(&column_model()), (0.0, 0.5)),
        );
    }
    set_theta_call_work(0);
}

// ---------------------------------------------------------------------------
// A plan map.
// ---------------------------------------------------------------------------

/// toy_source_decay_map (§1.6): a ForwardEuler leaf, then the map
/// `u ← u e^{−rΔ}` with `dt` bound to the map node's `Δ` (D132).
#[test]
fn plan_map_with_bind_dt() {
    let fx = repo().join("tests/conformance/plans/fixtures/toy_source_decay_map/map.run.json");
    let mut rc: Value = serde_json::from_str(&std::fs::read_to_string(fx).unwrap()).unwrap();
    let model = repo().join("tests/conformance/toys/source_decay_map.esm");
    let model: Value = serde_json::from_str(&std::fs::read_to_string(model).unwrap()).unwrap();
    rc["schedule"]["sequence"][0]["control"] = json!({"dt_scope": "global"});
    let spec = load("map", rc, Some(&model), (0.0, 4.0));
    let plan = plan_steps(&spec).unwrap();
    assert!(plan
        .steps
        .iter()
        .any(|s| matches!(s.kind, StepKind::Map { .. })));
    check("map", spec);
}

/// What M2 does not lower is refused before anything runs, naming it.
#[test]
fn split_refusals() {
    // A converged (Newton) θ-step is milestone M4's.
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 4,
        "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}}});
    let mut spec = load(
        "refuse.newton",
        column_rc(node),
        Some(&column_model()),
        (0.0, 0.1),
    );
    let e = run(&mut spec, StepBackend::XlaStep).unwrap_err();
    eprintln!("refuse.newton: {e}");
    assert!(e.contains("the xla_step backend does not lower"), "{e}");
    assert!(
        e.contains("neither a forward step nor a linearized θ-step"),
        "{e}"
    );
    // A θ-step over a scalar operator has no block reduction (dense LU).
    let (mut rc, model) = lag_case(json!(["Fp.cc"]), Value::Null, Value::Null, 0.0);
    rc["schedule"]["split_explicit"]["fast_alg"] = fast_alg("implicit");
    let mut spec = load("refuse.dense", rc, Some(&model), (0.0, 0.1));
    let e = run(&mut spec, StepBackend::XlaStep).unwrap_err();
    eprintln!("refuse.dense: {e}");
    assert!(e.contains("no certified block reduction"), "{e}");
}

/// The column toy with `nx` columns (4 in the fixture): every range over x
/// and the periodic wrap at column 4 rewritten to `nx`.
fn scaled_column_model(nx: usize) -> Value {
    let text = serde_json::to_string(&column_model()).unwrap();
    let text = text
        .replace("[1,4]", &format!("[1,{nx}]"))
        .replace("[2,4]", &format!("[2,{nx}]"))
        .replace("\"Col.A\",4,", &format!("\"Col.A\",{nx},"));
    let mut m: Value = serde_json::from_str(&text).unwrap();
    m["index_sets"]["x"]["size"] = json!(nx);
    m
}

/// An in-repo benchmark of a lowered `split_explicit` step against the
/// host stepper: the column toy's linearized θ-step split (as
/// `column_split_theta`) over `ESI_M2_COLUMNS` columns (default 1024) of 6
/// levels, `ESI_M2_STEPS` macro steps (default 40). Prints the fastest and
/// slowest of `ESI_M2_REPS` runs (default 5) of each (the host's whole
/// runs, xla_step's integration after one compile) and the compile time.
/// Run it single-threaded on a pinned core:
/// `taskset -c <core> cargo test ... --features xla --test xla_step_m2 -- --ignored --nocapture timing`.
#[test]
#[ignore]
fn timing_column_split() {
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (nx, steps, reps) = (
        env("ESI_M2_COLUMNS", 1024),
        env("ESI_M2_STEPS", 40),
        env("ESI_M2_REPS", 5),
    );
    let dt = 0.05;
    let node = json!({"slow": ["horizontal", "chemistry"], "fast": ["vertical"],
        "alg": "WRF_RK3", "substeps": 6, "fast_alg": fast_alg("implicit")});
    let mut spec = load(
        &format!("timing_{nx}"),
        column_rc(node),
        Some(&scaled_column_model(nx)),
        (0.0, dt * steps as f64),
    );
    let p = spec.problem.p.clone();
    let u0 = spec.u0();
    // The host stepper, whole runs.
    let mut host_t = Vec::new();
    let mut host = None;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        host = Some(run(&mut spec, StepBackend::Host).unwrap());
        host_t.push(t.elapsed().as_secs_f64());
    }
    let host = host.unwrap();
    // xla_step: one compile, then the integration alone, as the driver
    // runs it (no fault is expected here).
    let t = std::time::Instant::now();
    let (plan, prog) = compile(&spec, p.len(), None).unwrap();
    let need = needed_samples(&spec, &plan);
    let build = t.elapsed().as_secs_f64();
    let pb = prog.params(&p).unwrap();
    let mut xla_t = Vec::new();
    let mut last = Vec::new();
    for _ in 0..reps {
        let t = std::time::Instant::now();
        let mut buf = prog.upload(&u0).unwrap();
        let mut done = 0;
        for (s, _) in plan.samples.iter().zip(&need).filter(|x| *x.1) {
            while done < s.after {
                let end = (done + prog.kmax()).min(s.after);
                let (nb, fault) = prog.call(&buf, &pb, &plan.steps[done..end]).unwrap();
                assert!(fault.is_none(), "a device fault in the benchmark");
                buf = nb;
                done = end;
            }
        }
        last = prog.download(&buf).unwrap();
        xla_t.push(t.elapsed().as_secs_f64());
    }
    let rel = host
        .outputs
        .last()
        .unwrap()
        .1
        .iter()
        .zip(&last)
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
        .fold(0.0f64, f64::max);
    let range = |v: &[f64]| {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(0.0f64, f64::max);
        (lo, hi)
    };
    let ((hl, hh), (xl, xh)) = (range(&host_t), range(&xla_t));
    eprintln!(
        "timing: {nx} columns, {} DOFs, {steps} split steps, {reps} runs each; \
         host {hl:.4}..{hh:.4} s, xla_step {xl:.4}..{xh:.4} s, best ratio {:.2}x; \
         build+compile {build:.2} s; rel diff {rel:.1e}",
        spec.problem.n,
        hl / xl
    );
}
