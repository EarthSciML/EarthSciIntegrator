//! The handed-on observeds (spec/plan.md §6.14, D262) on the plan fixture
//! handed_observeds: the plan made with the pass and the plan made without
//! it give the same bits; a plan whose `handed` and documents disagree, or
//! whose reader's operator is differentiated, is refused at load; the
//! structural identity matches observeds by definition, not by name. The
//! Julia counterpart is julia/EarthSciIntegrator.jl/test/handed_observeds_runtime.jl.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{NodeRounds, RunSpec};
#[cfg(feature = "xla")]
use earthsci_integrator::{forcing::DataOptions, planned::load_plan_with};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/handed_observeds")
}

fn tmp(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("handed_observeds_runtime")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Plans the run config `rc` (its model the fixture's) into a fresh
/// directory `name`.
fn planned(name: &str, rc: &Value) -> PathBuf {
    planned_with(name, rc, |_| {})
}

/// As [`planned`], the model first edited by `edit`.
fn planned_with(name: &str, rc: &Value, edit: impl Fn(&mut Value)) -> PathBuf {
    let dir = tmp(name);
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(fixture().join("model.esm")).unwrap()).unwrap();
    edit(&mut model);
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("case.run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
    plan(
        &dir.join("case.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir.join("plan")))
    .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
    dir.join("plan")
}

fn run_config(case: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture().join(format!("{case}.run.json"))).unwrap())
        .unwrap()
}

fn plan_json(dir: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap()
}

/// Every output of a run of the plan in `dir`, and its outputs' bits.
fn outputs(dir: &Path) -> (Vec<(f64, Vec<f64>)>, Vec<u64>) {
    outputs_by(dir, NodeRounds::default())
}

fn outputs_by(dir: &Path, rounds: NodeRounds) -> (Vec<(f64, Vec<f64>)>, Vec<u64>) {
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_node_rounds(rounds);
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let again = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert_eq!(run.outputs, again.outputs);
    let bits = run
        .outputs
        .iter()
        .flat_map(|(_, u)| u.iter().map(|x| x.to_bits()))
        .collect();
    (run.outputs, bits)
}

fn load_error(dir: &Path) -> String {
    match load_plan::<f64>(dir) {
        Ok(_) => panic!("{}: the plan loaded", dir.display()),
        Err(e) => e.to_string(),
    }
}

#[test]
fn handed_observeds_give_the_same_bits() {
    let on = planned("on", &run_config("handed"));
    let off = planned("off", &run_config("unhanded"));
    let (pon, poff) = (plan_json(&on), plan_json(&off));
    assert!(poff.get("handed").is_none());
    assert_eq!(
        pon["handed"],
        json!([{
            "node": "root",
            "from": 1,
            "to": 3,
            "document": "derived/root.1.handed.esm",
            "observeds": ["R.p"],
            "readers": {
                "derived/dy.rhs.esm": {"R.q": "R.p"},
                "derived/dz.rhs.esm": {"R.p": "R.p", "R.q": "R.p"},
                "derived/hold.map.esm": {"R.q": "R.p"},
            },
        }])
    );
    assert_eq!(
        pon["derived"]["derived/root.1.handed.esm"]["kind"],
        "handed"
    );
    // R.q and R.p, one definition under two names (structural identity),
    // are one handed value; each is a state of the readers with the zero
    // right-hand side. R.r, which reads Y.y, keeps its definition, which
    // reads R.q.
    let dz: Value =
        serde_json::from_slice(&std::fs::read(on.join("derived/dz.rhs.esm")).unwrap()).unwrap();
    let vars = &dz["models"]["R"]["variables"];
    assert_eq!(vars["q"], json!({"type": "unknown", "default": 0.0}));
    assert_eq!(vars["p"], json!({"type": "unknown", "default": 0.0}));
    assert!(vars.get("r").is_some());
    assert!(vars.get("q2").is_none());
    // The documents the pass does not touch are the same bytes.
    for doc in ["derived/dx.rhs.esm", "derived/dx.jacobian.esm"] {
        if on.join(doc).exists() {
            assert_eq!(
                std::fs::read(on.join(doc)).unwrap(),
                std::fs::read(off.join(doc)).unwrap()
            );
        }
    }
    let (a, ua) = outputs(&on);
    let (b, ub) = outputs(&off);
    assert!(a.len() > 1);
    assert_eq!(a, b);
    assert_eq!(ua, ub);
}

/// A solve whose `last_pass` writes `Salt.W` closes the span of `Salt.twice`,
/// which reads it: the map after the solve computes the value anew (§6.14).
#[test]
fn a_last_pass_write_closes_the_span() {
    let model: Value =
        serde_json::from_slice(&std::fs::read(fixture().join("last_pass.esm")).unwrap()).unwrap();
    let mut rc = run_config("last_pass");
    rc["model"] = json!("model.esm");
    let on = planned_with("last_pass_on", &rc, |m| *m = model.clone());
    rc["passes"] = json!({"handed_observeds": false});
    let off = planned_with("last_pass_off", &rc, |m| *m = model.clone());
    let enabled = outputs(&on);
    assert_eq!(enabled, outputs(&off));
    let lp = load_plan::<f64>(&on).unwrap();
    let u = &enabled.0.last().unwrap().1;
    let end = |v: &str| -> Vec<f64> { lp.state_dofs[v].iter().map(|&j| u[j]).collect() };
    // Set before the solve, from W = 0; after it, from the W it left.
    assert_eq!(end("Salt.A"), [1.0; 3]);
    assert_eq!(end("Salt.B"), [10.0; 3]);
    let w = end("Salt.W");
    assert!(w.iter().all(|w| *w > 0.0), "{w:?}");
    let after: Vec<f64> = w.iter().map(|w| 100.0 + 2.0 * w).collect();
    assert_eq!(end("Salt.C"), after);
}

#[test]
fn pass_off_is_the_plan_without_the_pass() {
    // The pass off and a plan of a run config without the switch, made
    // before the pass existed, agree byte for byte through the fixtures'
    // goldens (tests/fixtures.rs); here, the pass off has no handed
    // document and every reader is its own observed's.
    let off = planned("off_only", &run_config("unhanded"));
    let p = plan_json(&off);
    assert!(p["derived"]
        .as_object()
        .unwrap()
        .values()
        .all(|d| d["kind"] != "handed"));
    let dz = std::fs::read_to_string(off.join("derived/dz.rhs.esm")).unwrap();
    let dz: Value = serde_json::from_str(&dz).unwrap();
    assert!(dz["models"]["R"]["variables"].get("q2").is_none());
    assert_eq!(
        dz["models"]["R"]["variables"]["q"],
        json!({"type": "unknown"})
    );
}

#[test]
fn a_differentiated_operator_never_reads_handed_values() {
    // dz implicit: its Jacobian document is built from its right-hand side,
    // so it is not a reader; dy and the map still share q.
    let mut rc = run_config("handed");
    rc["schedule"]["sequence"][2]["alg"] = json!("Rosenbrock23");
    let on = planned("implicit", &rc);
    let p = plan_json(&on);
    let readers = p["handed"][0]["readers"].as_object().unwrap();
    assert!(readers.contains_key("derived/dy.rhs.esm"));
    assert!(readers.contains_key("derived/hold.map.esm"));
    assert!(!readers.contains_key("derived/dz.rhs.esm"));
    let mut off_rc = rc.clone();
    off_rc["passes"] = json!({"handed_observeds": false});
    let off = planned("implicit_off", &off_rc);
    assert_eq!(outputs(&on), outputs(&off));

    // A plan that pairs a reader with a derivative built after the
    // substitution (its Jacobian document declares the handed state) is
    // refused at load.
    let base = planned("derivative", &run_config("handed"));
    let bad = tmp("derivative_bad");
    copy_dir(&base, &bad);
    // (The split Jacobian, D257, when the plan has one: the document the
    // runtime builds the operator's Jacobian from.)
    let jname = ["dy.split_jacobian.esm", "dy.jacobian.esm"]
        .into_iter()
        .find(|n| bad.join("derived").join(n).exists())
        .expect("dy's Jacobian document");
    let jp = bad.join("derived").join(jname);
    let mut jd: Value = serde_json::from_slice(&std::fs::read(&jp).unwrap()).unwrap();
    let r = &mut jd["models"]["R"];
    r["variables"]["q"] = json!({"type": "unknown", "default": 0.0});
    let eqs = r["equations"].as_array_mut().unwrap();
    let i = eqs
        .iter()
        .position(|e| e["lhs"] == json!("R.q"))
        .expect("q's definition");
    eqs[i] = json!({"lhs": {"op": "D", "args": ["R.q"], "wrt": "t"}, "rhs": 0.0});
    // (Any of its handed states.)
    std::fs::write(&jp, serde_json::to_vec(&jd).unwrap()).unwrap();
    let e = load_error(&bad);
    assert!(
        e.contains(jname) && e.contains("after the substitution"),
        "{e}"
    );
}

/// `D(Y.y) = c` as `D(Y.y) = ifelse(Y.y > 0.5, c, 0)`, in the equations
/// `eqs` (`y` the name of the state there).
fn switch_y(eqs: &mut Value, y: &str) {
    let eqs = eqs.as_array_mut().unwrap();
    let e = eqs
        .iter_mut()
        .find(|e| e["lhs"]["op"] == "D" && e["lhs"]["args"][0] == y)
        .expect("y's equation");
    let rhs = e["rhs"].take();
    e["rhs"] = json!({"op": "ifelse", "args": [{"op": ">", "args": [y, 0.5]}, rhs, 0.0]});
}

/// Plans `rc` with dy's right-hand side switched at y = 0.5, checks that
/// the results are those with the pass off, and says whether dy reads the
/// value handed on; dz and the map do in every case.
fn dy_reads(name: &str, rc: &Value) -> bool {
    let edit = |m: &mut Value| switch_y(&mut m["models"]["Y"]["equations"], "y");
    let on = planned_with(name, rc, edit);
    let mut off_rc = rc.clone();
    off_rc["passes"] = json!({"handed_observeds": false});
    let off = planned_with(&format!("{name}_off"), &off_rc, edit);
    assert_eq!(outputs(&on), outputs(&off), "{name}");
    let p = plan_json(&on);
    // Nothing is handed on for one reader.
    let Some(readers) = p["handed"][0]["readers"].as_object() else {
        return false;
    };
    // A leaf with frozen operators has no reader documents (§6.14).
    let frozen = !rc["schedule"]["sequence"][2]["frozen"].is_null();
    assert_eq!(readers.contains_key("derived/dz.rhs.esm"), !frozen);
    assert!(readers.contains_key("derived/hold.map.esm"));
    readers.contains_key("derived/dy.rhs.esm")
}

/// An adaptive explicit leaf of `op`.
fn adaptive(op: &str) -> Value {
    json!({"leaf": op, "alg": "Tsit5", "control": {"reltol": 1e-8, "abstol": 1e-10}})
}

#[test]
fn frozen_hold_mode_is_not_an_adaptive_operator() {
    let schedule = json!({"sequence": [
        {"leaf": "tendency", "dt": "step"},
        {"leaf": "flow", "frozen": [{"every": "radiation", "period": 600, "hold": "tendency"}]}
    ]});
    assert_eq!(
        earthsci_integrator_planner::handed::adaptive_operators(&schedule),
        ["flow".to_string(), "radiation".to_string()].into()
    );
}

#[test]
fn adaptive_comparison_sets_the_shared_surface_zero_side() {
    let mut rc = run_config("unhanded");
    rc["schedule"]["sequence"][2] = adaptive("dz");
    let dir = planned_with("shared_surface", &rc, |m| {
        // At the initial z, fixed dy takes the negative side, adaptive dz
        // takes the positive side and advances z at unit speed (§16.1).
        for (component, op, z) in [("Y", ">", "Z.z"), ("Z", ">=", "z")] {
            m["models"][component]["equations"][0]["rhs"] = json!({
                "op": "ifelse", "args": [{"op": op, "args": [z, 0.2]}, 1.0, 0.0]
            });
        }
    });
    let lp = load_plan::<f64>(&dir).unwrap();
    let z = lp.state_dofs["Z.z"][0];
    let sides = |name: &str| {
        lp.problem
            .operators
            .iter()
            .find(|op| op.name() == name)
            .unwrap()
            .switch_zero_sides()
    };
    assert!(sides("dy").is_empty());
    assert_eq!(sides("dz"), [(0, 1)]);
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert!(run.outputs.len() > 1);
    for (t, u) in run.outputs {
        assert!((u[z] - (0.2 + t)).abs() < 1e-12);
    }
}

#[test]
fn a_switched_operator_of_a_fixed_step_leaf_reads_handed_values() {
    // The leaf has a `dt`, so it locates no surface and evaluates the
    // `ifelse` as written.
    let mut rc = run_config("handed");
    assert!(dy_reads("switching_fixed", &rc));
    // Nor does another fixed-step leaf that holds the operator `frozen`.
    rc["schedule"]["sequence"][2]["frozen"] = json!(["dy"]);
    assert!(dy_reads("switching_fixed_frozen", &rc));
}

#[test]
fn an_operator_that_locates_switching_surfaces_never_reads_handed_values() {
    // Its surfaces are located from its right-hand side as written.
    let mut rc = run_config("handed");
    rc["schedule"]["sequence"][1] = adaptive("dy");
    assert!(!dy_reads("switching_adaptive", &rc));
    // So it is when a fixed-step leaf advances dy and an adaptive leaf holds
    // it `frozen`: that leaf locates its surfaces too.
    let mut frozen = run_config("handed");
    frozen["schedule"]["sequence"][2] = adaptive("dz");
    frozen["schedule"]["sequence"][2]["frozen"] = json!(["dy"]);
    assert!(!dy_reads("switching_frozen", &frozen));
    // Without the `ifelse` it is a reader.
    let base = planned("switching_base", &rc);
    let p = plan_json(&base);
    assert!(p["handed"][0]["readers"]
        .get("derived/dy.rhs.esm")
        .is_some());

    // A plan whose reader has switching surfaces an adaptive leaf locates
    // is refused at load.
    let bad = tmp("switching_bad");
    copy_dir(&base, &bad);
    let rp = bad.join("derived/dy.rhs.esm");
    let mut rd: Value = serde_json::from_slice(&std::fs::read(&rp).unwrap()).unwrap();
    switch_y(&mut rd["models"]["Y"]["equations"], "Y.y");
    std::fs::write(&rp, serde_json::to_vec(&rd).unwrap()).unwrap();
    let e = load_error(&bad);
    assert!(
        e.contains("dy.rhs.esm") && e.contains("located switching surfaces"),
        "{e}"
    );
}

#[test]
fn a_document_evaluated_outside_a_span_never_reads_its_values() {
    // The map runs first and last: at child 0 the span from child 2 is not
    // open, so the map does not read its values; dy and dz still do.
    let mut rc = run_config("handed");
    let seq = rc["schedule"]["sequence"].as_array_mut().unwrap();
    let hold = seq[3].clone();
    seq.insert(0, hold);
    let on = planned("twice", &rc);
    let p = plan_json(&on);
    let h = p["handed"].as_array().unwrap();
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!(h[0]["from"], 2);
    let readers = h[0]["readers"].as_object().unwrap();
    assert!(!readers.contains_key("derived/hold.map.esm"));
    assert!(readers.contains_key("derived/dy.rhs.esm"));
    assert!(readers.contains_key("derived/dz.rhs.esm"));
    let mut off_rc = rc.clone();
    off_rc["passes"] = json!({"handed_observeds": false});
    let off = planned("twice_off", &off_rc);
    assert_eq!(outputs(&on), outputs(&off));
}

#[test]
fn a_shared_macro_limit_is_evaluated_outside_the_subcycle_span() {
    let mut rc = run_config("handed");
    rc["step"] = json!({"limits": ["R.q"]});
    let dy = rc["schedule"]["sequence"][1].take();
    rc["schedule"]["sequence"][1] = json!({
        "subcycle": {"sequence": [dy]},
        "limits": ["R.q"],
    });

    let on = planned("shared_limit", &rc);
    assert!(plan_json(&on)["handed"]
        .as_array()
        .unwrap()
        .iter()
        .all(|h| { h["readers"].get("derived/R.q.limit.esm").is_none() }));
    rc["passes"] = json!({"handed_observeds": false});
    assert_eq!(outputs(&on), outputs(&planned("shared_limit_off", &rc)));
}

#[test]
fn a_map_used_in_split_stages_is_evaluated_outside_the_span() {
    let mut rc = run_config("handed");
    let seq = rc["schedule"]["sequence"].as_array_mut().unwrap();
    seq.remove(2); // dz advances in the split node.
    seq.remove(0); // dx advances in the split node.
    seq.push(json!({
        "split_explicit": {
            "slow": "dx", "fast": ["dz"], "alg": "WRF_RK3", "substeps": 2,
            "stage_map": ["hold"],
        },
    }));
    let on = planned("stage_map", &rc);
    assert!(plan_json(&on).get("handed").is_none());
    rc["passes"] = json!({"handed_observeds": false});
    assert_eq!(outputs(&on), outputs(&planned("stage_map_off", &rc)));
}

#[test]
fn a_plan_whose_handed_and_documents_disagree_is_refused() {
    let on = planned("disagree", &run_config("handed"));
    // A reader the plan does not list: dy declares R.q as a state the model
    // does not have.
    let a = tmp("disagree_unlisted");
    copy_dir(&on, &a);
    let mut pj = plan_json(&a);
    pj["handed"][0]["readers"]
        .as_object_mut()
        .unwrap()
        .remove("derived/dy.rhs.esm");
    std::fs::write(a.join("plan.json"), serde_json::to_vec(&pj).unwrap()).unwrap();
    let e = load_error(&a);
    assert!(e.contains("states"), "{e}");
    // A listed state the document does not declare.
    let b = tmp("disagree_undeclared");
    copy_dir(&on, &b);
    let mut pj = plan_json(&b);
    pj["handed"][0]["readers"]["derived/dx.rhs.esm"] = json!({"R.q": "R.p"});
    std::fs::write(b.join("plan.json"), serde_json::to_vec(&pj).unwrap()).unwrap();
    let e = load_error(&b);
    assert!(
        e.contains("dx.rhs.esm") && e.contains("declares no state R.q"),
        "{e}"
    );
    // A span of a sequence the schedule does not have.
    let c = tmp("disagree_node");
    copy_dir(&on, &c);
    let mut pj = plan_json(&c);
    pj["handed"][0]["node"] = json!("nowhere");
    std::fs::write(c.join("plan.json"), serde_json::to_vec(&pj).unwrap()).unwrap();
    let lp = load_plan::<f64>(&c).unwrap();
    let e = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .err()
        .expect("refused")
        .to_string();
    assert!(e.contains("nowhere"), "{e}");
}

/// Two leaves share `Salt.q = K (1 + C)` with a third leaf after the solve.
/// The solve evaluates its own `q` in the residual and snap predicate even
/// while that span is open. With `relax.group`, cell 3 stops early and
/// cell 2 snaps at the cells still taking passes (D190). So it does where
/// its passes are made at the solve's cells alone, and where they are made in
/// shared calls with a lane per cell. By default the solve's own `q` is in its
/// operator's invariant document (spec/plan.md §6.13), which the residual reads; without that
/// pass the residual defines it.
#[test]
fn a_relaxation_at_cells_never_reads_handed_values() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(fx.join("model.esm")).unwrap()).unwrap();
    let cell = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": e});
    let ix = |x: &str| json!({"op": "index", "args": [x, "i"]});
    let salt = &mut m["models"]["Salt"];
    salt["variables"]["E0"]["default"] = json!([0.0, 0.8, 0.0]);
    for x in ["X", "Y", "C"] {
        salt["variables"][x] = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
    }
    salt["variables"]["X"]["default"] = json!(1.0);
    salt["variables"]["Y"]["default"] = json!(2.0);
    salt["variables"]["q"] = json!({"type": "unknown", "shape": ["cell"]});
    let eqs = salt["equations"].as_array_mut().unwrap();
    // S = L/q and the algebraic equation is 1 - (T - E)/q = 0.
    assert_eq!(eqs[1]["lhs"], json!("S"));
    eqs[1]["rhs"]["expr"]["args"][1] = ix("q");
    let denominator = &mut eqs[6]["lhs"]["expr"]["args"][1]["args"][1];
    assert_eq!(*denominator, ix("K"));
    *denominator = ix("q");
    // Small's "under 1% of the total" reads q in place of T.
    let under = &mut eqs[4]["rhs"]["expr"]["args"][0]["args"][2]["args"][1];
    assert_eq!(under["args"][1], ix("T"));
    under["args"][1] = ix("q");
    eqs.push(json!({"lhs": "q", "rhs": cell(json!({"op": "*", "args": [ix("K"), {"op": "+", "args": [1.0, ix("C")]}]}))}));
    for (x, k) in [("X", -0.5), ("Y", -0.25)] {
        eqs.push(
            json!({"lhs": cell(json!({"op": "D", "args": [ix(x)], "wrt": "t"})),
            "rhs": cell(json!({"op": "*", "args": [k, ix("q"), ix(x)]}))}),
        );
    }
    eqs.push(
        json!({"lhs": cell(json!({"op": "D", "args": [ix("C")], "wrt": "t"})),
        "rhs": cell(json!({"op": "*", "args": [0.1, ix("q")]}))}),
    );
    let rc0: Value =
        serde_json::from_slice(&std::fs::read(fx.join("relax.run.json")).unwrap()).unwrap();
    let mut solve = rc0["schedule"].clone();
    solve["method"]["relax"]["group"] = json!(["cell"]);
    let leaf = |op: &str| json!({"leaf": op, "alg": "ForwardEuler", "dt": "step", "control": {"dt_scope": "global"}});
    let rc = |on: bool, invariants: bool| {
        let mut passes = json!({"handed_observeds": on});
        if !invariants {
            passes["solve_invariants"] = json!(false);
        }
        json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {
                "salt": {"select": {"variables": ["Salt.E"]}},
                "dx": {"select": {"variables": ["Salt.X"]}},
                "dy": {"select": {"variables": ["Salt.Y"]}},
                "dc": {"select": {"variables": ["Salt.C"], "terms": ["Salt"]}}
            },
            "step": {"dt": 1},
            "schedule": {"sequence": [leaf("dx"), leaf("dy"), solve.clone(), leaf("dc")]},
            "passes": passes
        })
    };
    let [by_default, without] = [true, false].map(|invariants| {
        let plans: Vec<PathBuf> = [true, false]
            .iter()
            .map(|&on| {
                let dir = tmp(&format!("relax_cells_{on}_{invariants}"));
                std::fs::write(dir.join("model.esm"), serde_json::to_vec(&m).unwrap()).unwrap();
                std::fs::write(
                    dir.join("case.run.json"),
                    serde_json::to_vec(&rc(on, invariants)).unwrap(),
                )
                .unwrap();
                plan(
                    &dir.join("case.run.json"),
                    &Options::default(),
                    &AstDiffBands,
                )
                .and_then(|p| p.write(&dir.join("plan")))
                .unwrap_or_else(|e| panic!("plan: {e}"));
                dir.join("plan")
            })
            .collect();
        let p = plan_json(&plans[0]);
        assert_eq!(p["operators"]["salt"]["frozen_gives_residual"], json!(true));
        let [span] = p["handed"]
            .as_array()
            .expect("the leaves share q")
            .as_slice()
        else {
            panic!("expected one handed span: {}", p["handed"]);
        };
        // The solve is child 2, between the first and last readers.
        assert_eq!(span["node"], "root");
        assert_eq!(span["from"], 0);
        assert_eq!(span["to"], 3);
        assert_eq!(
            span["readers"],
            json!({
                "derived/dx.rhs.esm": {"Salt.q": "Salt.q"},
                "derived/dy.rhs.esm": {"Salt.q": "Salt.q"},
                "derived/dc.rhs.esm": {"Salt.q": "Salt.q"},
            })
        );
        let equations = |document: &str| -> Vec<Value> {
            let path = plans[0].join("derived").join(document);
            let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            document["models"]["Salt"]["equations"]
                .as_array()
                .unwrap()
                .clone()
        };
        let residual = equations("salt.residual.esm");
        let defines = |eqs: &[Value]| eqs.iter().any(|e| e["lhs"] == "Salt.q");
        if invariants {
            // The residual reads it as a state that its invariant document fills.
            let read = p["operators"]["salt"]["invariant"].as_array().unwrap();
            assert!(read.contains(&json!("Salt.q")), "{read:?}");
            assert!(defines(&equations("salt.invariant.esm")));
            assert!(!defines(&residual), "{residual:?}");
            let held = json!({"op": "D", "args": ["Salt.q"], "wrt": "t"});
            assert!(residual.iter().any(|e| e["lhs"] == held), "{residual:?}");
        } else {
            assert!(p["operators"]["salt"].get("invariant").is_none());
            assert!(defines(&residual), "{residual:?}");
        }
        let [(a, ua), (_, shared)] = [(NodeRounds::Off, "cells"), (NodeRounds::Direct, "lanes")]
            .map(|(rounds, at)| {
                let was_enabled = profile::enabled();
                profile::reset();
                profile::set_enabled(true);
                let (a, ua) = outputs_by(&plans[0], rounds);
                profile::set_enabled(was_enabled);
                let report = profile::report();
                assert!(
                    report["documents"].as_array().unwrap().iter().any(|d| {
                        d["document"] == "salt.frozen_residual"
                            && d["at"] == at
                            && d["evaluations"].as_u64().unwrap() > 0
                    }),
                    "{at}: {report:#}"
                );
                let (b, ub) = outputs_by(&plans[1], rounds);
                assert_eq!(a, b, "{at}");
                assert_eq!(ua, ub, "{at}");
                (a, ua)
            });
        assert_eq!(ua, shared);
        // Cell 2 snapped to its lower bound.
        let lp = load_plan::<f64>(&plans[0]).unwrap();
        let e = lp.problem.algebraic["salt"].dofs[1];
        assert_eq!(a.last().unwrap().1[e], 0.0);
        (a, ua)
    });
    assert_eq!(by_default, without);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

/// Handed values are states the runtime fills at each evaluation of a
/// reader; the per-document XLA compiler (DataOptions::compiler) takes the
/// state as its input, so the plan with the pass runs under it and gives
/// the native run's outputs (bit for bit with XLA:CPU restricted to AVX,
/// `XLA_FLAGS=--xla_cpu_max_isa=AVX`; otherwise within 1e-11, as XLA:CPU
/// contracts into fused multiply-adds), as the plan without the pass does.
#[cfg(feature = "xla")]
#[test]
fn xla_compiler_reads_handed_values() {
    let data = DataOptions {
        compiler: Some(earthsci_ast::Compiler::Xla),
        ..Default::default()
    };
    let run = |dir: &Path, data: &DataOptions| {
        let lp = load_plan_with::<f64>(dir, data).unwrap_or_else(|e| panic!("load: {e}"));
        let spec =
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap().outputs
    };
    let on = planned("xla_on", &run_config("handed"));
    let off = planned("xla_off", &run_config("unhanded"));
    assert!(plan_json(&on).get("handed").is_some());
    let native = run(&on, &DataOptions::default());
    let (xon, xoff) = (run(&on, &data), run(&off, &data));
    assert!(native.len() > 1);
    let strict = std::env::var("XLA_FLAGS").is_ok_and(|f| {
        f.split_whitespace()
            .any(|a| a == "--xla_cpu_max_isa=AVX" || a.starts_with("--xla_cpu_max_isa=SSE"))
    });
    for other in [&xon, &xoff] {
        assert_eq!(native.len(), other.len());
        for ((tr, xr), (ta, xa)) in native.iter().zip(other) {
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
    // The pass changes no bit under XLA either.
    assert_eq!(xon, xoff);
}
