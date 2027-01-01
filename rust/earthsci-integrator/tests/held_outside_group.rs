//! Held inputs a group's leaf reads at another group's cell (spec/methods.md
//! §18.5, D283): the leaf holds them at every element it reads, and what an
//! evaluation at the group's cells leaves elsewhere changes nothing. One
//! test, because what is left there is set for the process.

use earthsci_integrator::algebraic::{
    Entries, FrozenEval, HeldElements, RegimeReads, ValuesWithResidual,
};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_with_array_inputs, set_unspecified};
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{locate_stats, ForwardRun, GroupLocate, RunSpec, SNode};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

const C: [f64; 4] = [0.5, 0.7, 0.9, 1.1];

fn faq(expr: Value) -> Value {
    json!({"op": "faq", "args": [], "output_idx": ["i"],
        "ranges": {"i": {"from": "cell"}}, "expr": expr})
}

fn ix(v: &str, i: Value) -> Value {
    json!({"op": "index", "args": [v, i]})
}

/// The next cell, the last one's own.
fn next(n: usize) -> Value {
    json!({"op": "min", "args": [{"op": "+", "args": ["i", 1]}, n]})
}

/// Boxes, one per element of `c`, `x' = rate`, with the observeds `observeds` (name, shape,
/// definition) and the parameter `c`, one group per cell.
fn inputs(
    case: &str,
    rate: Value,
    observeds: &[(&str, Value, Value)],
    c: &[f64],
    subcycle: Value,
) -> PathBuf {
    let mut variables = json!({
        "x": {"type": "unknown", "shape": ["cell"], "default": (1..=c.len()).map(|i| i as f64).collect::<Vec<_>>()},
        "c": {"type": "parameter", "shape": ["cell"], "default": c},
        "h": {"type": "parameter", "default": 0.25}
    });
    let mut equations =
        vec![json!({"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": faq(rate)})];
    for (name, shape, rhs) in observeds {
        variables[name] = json!({"type": "unknown", "shape": shape, "description": "a held input"});
        equations.push(json!({"lhs": name, "rhs": rhs}));
    }
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "held_outside_group"},
        "index_sets": {"cell": {"kind": "interval", "size": c.len()},
            "level": {"kind": "interval", "size": 2}},
        "models": {"Box": {"variables": variables, "equations": equations}},
        "solver": {"time_span": {"start": 0, "end": 2}}
    });
    let mut node =
        json!({"id": "groups", "group": ["cell"], "limits": [{"max": 0.25}], "resolution": "none"});
    node.as_object_mut()
        .unwrap()
        .extend(subcycle.as_object().unwrap().clone());
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"relax": {"select": {"components": "Box"}}},
        "step": {"dt": 1},
        "schedule": {"sequence": [node]}
    });
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("held_outside_group")
        .join(case);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    dir
}

/// The plan of `dir`, the array parameters `arrays` read from run-time slots.
fn load(case: &str, dir: &Path, arrays: &[&str]) -> RunSpec<f64> {
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan_with_array_inputs::<f64, _>(&out, &DataOptions::default(), arrays)
        .unwrap_or_else(|e| panic!("{case}: load: {e}"));
    RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case}: run spec: {e}"))
}

/// The run's outputs and substeps, the same with whatever is left at the
/// elements an evaluation at cells does not specify, on one thread and on
/// several; `whole` when it samples held inputs over the whole domain.
fn run(case: &str, dir: &Path, whole: bool) -> ForwardRun<f64> {
    let spec = load(case, dir, &[]);
    let bits = |r: &ForwardRun<f64>| -> Vec<Vec<u64>> {
        r.outputs
            .iter()
            .map(|(t, u)| std::iter::once(t).chain(u).map(|x| x.to_bits()).collect())
            .collect()
    };
    let mut first: Option<ForwardRun<f64>> = None;
    for left in [0.0, f64::NAN, 1e300, -3.5, 0.0] {
        set_unspecified(left);
        for threads in [1, 2, 4] {
            spec.set_threads(threads);
            let what = format!("{case}, {left} left outside, {threads} threads");
            let r = spec
                .forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let Some(f) = &first else {
                first = Some(r);
                continue;
            };
            assert_eq!(bits(f), bits(&r), "{what}: outputs");
            assert_eq!(
                format!("{:?}", f.tape.records),
                format!("{:?}", r.tape.records),
                "{what}: records"
            );
        }
    }
    set_unspecified(0.0);
    let samples = group_samples(&spec);
    assert!(samples.as_object().is_some_and(|s| !s.is_empty()));
    // A regime is evaluated at the cells whose regimes the group reads.
    for (what, counts) in samples.as_object().unwrap() {
        assert_scope(case, counts, whole && what == "held_inputs");
    }
    // Held inputs are copied at the domain's length only where a reader is
    // evaluated over the whole domain; switching values never are.
    let copied = profile::domain_copies();
    assert_eq!(
        copied.iter().any(|(w, ..)| w.starts_with("held")),
        whole,
        "{case}: {copied:?}"
    );
    assert!(
        copied.iter().all(|(w, ..)| !w.starts_with("switching")),
        "{case}: {copied:?}"
    );
    first.unwrap()
}

fn group_samples(spec: &RunSpec<f64>) -> Value {
    profile::reset();
    profile::set_enabled(true);
    let result = spec.forward(&spec.u0(), &spec.problem.p);
    profile::set_enabled(false);
    result.unwrap();
    profile::report()["run"]["group_samples"].clone()
}

fn assert_scope(case: &str, counts: &Value, whole: bool) {
    let group = counts["group"].as_u64().unwrap();
    let domain = counts["domain"].as_u64().unwrap();
    assert_eq!((group > 0, domain > 0), (!whole, whole), "{case}: {counts}");
}

// Each cell samples once per Euler step, copying each binding separately.
fn assert_held_copies(case: &str, cells: u64, bindings: u64) {
    let samples = 8 * cells;
    // One cell array and, for the two-binding fixture, one scalar.
    let bytes = samples * (cells + bindings - 1) * 8;
    let copies = profile::domain_copies();
    assert_eq!(
        copies.iter().find(|(w, ..)| *w == "held inputs"),
        Some(&("held inputs", samples * bindings, bytes)),
        "{case}: {copies:?}"
    );
}

/// Eight forward Euler steps of 0.25 of `x' = target(i, t) - x`, by hand.
fn check(case: &str, run: &ForwardRun<f64>, target: impl Fn(usize, f64) -> f64) {
    let mut x = [1.0, 2.0, 3.0, 4.0];
    for k in 0..8 {
        let t = 0.25 * f64::from(k);
        x = std::array::from_fn(|i| x[i] + 0.25 * (target(i, t) - x[i]));
    }
    let end = &run.outputs.last().unwrap().1;
    for (a, b) in end.iter().zip(x) {
        assert!((a - b).abs() < 1e-12, "{case}: {end:?}, by hand {x:?}");
    }
}

#[test]
fn a_leaf_holds_its_inputs_at_every_element_it_reads() {
    let here = || json!("i");
    let minus_x = |a: Value| json!({"op": "-", "args": [a, ix("x", here())]});
    let growth = json!({"op": "+", "args": [1.0, "t"]});
    let h = (
        "H",
        json!(["cell"]),
        faq(json!({"op": "*", "args": [ix("c", here()), growth]})),
    );
    let euler = |freeze: Value| {
        json!({"subcycle": {"leaf": "relax", "alg": "ForwardEuler", "dt": "step",
            "freeze": freeze, "control": {"dt_scope": "global"}}})
    };

    let case = "next cell";
    let dir = inputs(
        "next",
        minus_x(ix("H", next(C.len()))),
        std::slice::from_ref(&h),
        &C,
        euler(json!(["Box.H"])),
    );
    check(case, &run(case, &dir, true), |i, t| {
        C[usize::min(i + 1, 3)] * (1.0 + t)
    });
    assert_held_copies(case, 4, 1);
    // The reader needs the whole domain, but sampling still occurs in a group.
    let report = profile::report();
    let held = report["documents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["document"] == "relax.held" && row["at"] == "domain")
        .unwrap_or_else(|| panic!("{}", report["documents"]));
    assert!(held["in_groups"].as_u64().unwrap() > 0);
    assert!(held["reason"]
        .as_str()
        .unwrap()
        .contains("beyond the group's cells"));
    // Its own cell, with an input that has no cell: EarthSciAST has no
    // evaluation at cells of a rule that reads one.
    let case = "own cell and a scalar";
    let g = ("G", json!([]), growth.clone());
    let rate = minus_x(json!({"op": "*", "args": [ix("H", here()), "G"]}));
    let dir = inputs(
        "own",
        rate.clone(),
        &[h.clone(), g.clone()],
        &C,
        euler(json!(["Box.H", "Box.G"])),
    );
    check(case, &run(case, &dir, true), |i, t| {
        C[i] * (1.0 + t) * (1.0 + t)
    });
    assert_held_copies(case, 4, 2);
    // The same two leaves with eight cells. Evaluated over the whole domain,
    // they have their held inputs sampled there whole (D283).
    for (case, rate, held, freeze) in [
        (
            "next8",
            minus_x(ix("H", next(8))),
            vec![h.clone()],
            json!(["Box.H"]),
        ),
        ("own8", rate, vec![h, g.clone()], json!(["Box.H", "Box.G"])),
    ] {
        let dir = inputs(case, rate, &held, &[0.5; 8], euler(freeze));
        let samples = group_samples(&load(case, &dir, &[]));
        assert_scope(case, &samples["held_inputs"], true);
        assert_held_copies(case, 8, held.len() as u64);
    }

    // A held input that is a subscript, in a leaf evaluated over the whole
    // domain (it reads a scalar too): the other cells' subscripts are
    // evaluated with it, and an undefined one is out of range.
    let k = (
        "K",
        json!(["cell"]),
        faq(json!({"op": "ifelse", "args": [{"op": ">", "args": ["i", 2]}, 4, 2]})),
    );
    for (case, at, shift) in [
        ("subscript", here(), 0),
        ("subscript of the next cell", next(C.len()), 1),
    ] {
        let rate = minus_x(json!({"op": "*", "args": [ix("c", ix("K", at)), "G"]}));
        let held = [k.clone(), g.clone()];
        let dir = inputs(case, rate, &held, &C, euler(json!(["Box.K", "Box.G"])));
        check(case, &run(case, &dir, true), |i, t| {
            C[if usize::min(i + shift, 3) >= 2 { 3 } else { 1 }] * (1.0 + t)
        });
    }

    // A located regime of the next cell: the run of the model whose own
    // regime is that one.
    let trials = json!({
        "subcycle": {"leaf": "relax", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
            "control": {"dt_scope": "global"}},
        "tolerance": {"reltol": 1e-4, "abstol": 1e-8, "hold": ["Box.on"], "locate": ["Box.on"]}
    });
    let on = |i: Value| {
        let above = json!({"op": ">", "args": [ix("c", i), 0.8]});
        (
            "on",
            json!(["cell"]),
            faq(json!({"op": "ifelse", "args": [above, 1, 0]})),
        )
    };
    let of = |i: Value| minus_x(ix("on", i));
    let far = inputs(
        "regime",
        of(next(C.len())),
        &[on(here())],
        &C,
        trials.clone(),
    );
    let own = inputs(
        "regime_own",
        of(here()),
        &[on(here())],
        &[C[1], C[2], C[3], C[3]],
        trials.clone(),
    );
    let (far_run, own_run) = (
        run("next cell's regime", &far, true),
        run("own regime", &own, false),
    );
    let end = |r: &ForwardRun<f64>| -> Vec<u64> {
        r.outputs
            .last()
            .unwrap()
            .1
            .iter()
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(end(&far_run), end(&own_run), "the next cell's regime");

    // The same regime in every cell, as a subscript. Pinned only where a
    // group reads it, it still needs a valid value everywhere else.
    let table = (
        "on",
        json!(["cell"]),
        faq(json!({"op": "ifelse", "args": [{"op": ">", "args": ["t", 0.7]}, 4, 2]})),
    );
    let [far, own] = [next(C.len()), here()].map(|at| {
        let whole = at != here();
        let case = if whole {
            "regime subscript"
        } else {
            "own regime subscript"
        };
        let rate = minus_x(ix("c", ix("on", at)));
        let dir = inputs(case, rate, std::slice::from_ref(&table), &C, trials.clone());
        run(case, &dir, whole)
    });
    assert_eq!(
        end(&far),
        end(&own),
        "the next cell's regime as a subscript"
    );

    let dir = inputs(
        "regime8",
        of(next(8)),
        &[on(here())],
        &[0.5; 8],
        trials.clone(),
    );
    let samples = group_samples(&load("regime8", &dir, &[]));
    assert_scope("regime8", &samples["switching_values"], false);
    assert!(profile::domain_copies()
        .iter()
        .all(|(w, ..)| !w.starts_with("switching")));

    // Reducing over levels gives one regime but two switching values per
    // cell. Reading the next regime must not copy every cell's switches.
    for n in [4, 8] {
        let case = format!("reduced{n}");
        let above = json!({"op": ">", "args": [{"op": "+", "args": [ix("c", here()), "t"]}, "j"]});
        let reduced = json!({"op": "faq", "args": [], "output_idx": ["i"], "reduce": "+",
            "ranges": {"i": {"from": "cell"}, "j": {"from": "level"}},
            "expr": {"op": "ifelse", "args": [above, 1, 0]}});
        let dir = inputs(
            &case,
            of(next(n)),
            &[("on", json!(["cell"]), reduced)],
            &vec![1.5; n],
            trials.clone(),
        );
        let samples = group_samples(&load(&case, &dir, &[]));
        assert_scope(&case, &samples["switching_values"], false);
        let copies = profile::domain_copies();
        assert!(
            copies.iter().all(|(w, ..)| !w.starts_with("switching")),
            "{case}: {copies:?}"
        );
    }

    // The leaf reads its own on[i]. Only the producer reads a neighboring
    // state, so both producer documents fall back to whole-domain evaluation.
    let above = json!({"op": ">", "args": [ix("Source.y", next(C.len())), 10.0]});
    let remote_producer = (
        "on",
        json!(["cell"]),
        faq(json!({"op": "ifelse", "args": [above, 1, 0]})),
    );
    let dir = inputs(
        "remote_producer",
        of(here()),
        &[remote_producer],
        &C,
        trials,
    );
    let model_path = dir.join("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["models"]["Source"] = json!({
        "variables": {"y": {"type": "unknown", "shape": ["cell"], "default": 1.0}},
        "equations": [{"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": faq(json!(1.0))}]
    });
    std::fs::write(model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let config_path = dir.join("run.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["operators"]["source"] = json!({"select": {"components": "Source"}});
    config["schedule"]["sequence"]
        .as_array_mut()
        .unwrap()
        .push(json!({"leaf": "source", "alg": "ForwardEuler", "dt": "step"}));
    std::fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();

    let spec = load("remote producer", &dir, &[]);
    let SNode::Sequence { children, .. } = &spec.schedule.root else {
        panic!("expected a sequence");
    };
    let SNode::GroupedSubcycle {
        tolerance: Some(tol),
        ..
    } = &children[0]
    else {
        panic!("expected a grouped subcycle under tolerance");
    };
    let locate = tol.locate.as_ref().unwrap();
    let _ = GroupLocate {
        doc: locate.doc.clone(),
        located: locate.located.clone(),
        of: locate.of.clone(),
    };
    let samples = group_samples(&spec);
    assert_scope("held producer fallback", &samples["held_inputs"], true);
    assert_scope(
        "switching producer fallback",
        &samples["switching_values"],
        true,
    );

    assert!(profile::domain_copies()
        .iter()
        .all(|(w, ..)| !w.starts_with("switching")));

    // A leaf that binds its step size and reads an array parameter: no group
    // compares or copies the array parameters, the estimate of its first
    // trial size included, and the buffers the leaves bind their parameters
    // in are as many for eight groups as for four.
    let bound = |c: &[f64]| {
        let trials = json!({
            "subcycle": {"leaf": "relax", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                "bind_dt": {"Box.h": "leaf"}, "control": {"dt_scope": "global"}},
            "tolerance": {"reltol": 1e-4, "abstol": 1e-8}
        });
        let rate = json!({"op": "*", "args": [minus_x(ix("c", here())),
            {"op": "+", "args": [1.0, "h"]}]});
        let dir = inputs(&format!("bound{}", c.len()), rate, &[], c, trials);
        let spec = load("bound", &dir, &["Box.c"]);
        profile::reset();
        profile::set_enabled(true);
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        profile::set_enabled(false);
        let copies = profile::domain_copies();
        copies.iter().map(|&(w, n, _)| (w, n)).collect::<Vec<_>>()
    };
    let (four, eight) = (bound(&[0.5; 4]), bound(&[0.5; 8]));
    let arrays = "array parameters compared or copied";
    assert!(four.iter().all(|&(what, _)| what != arrays), "{four:?}");
    assert_eq!(four, eight, "domain-sized copies by the number of groups");

    // A located regime of another group's cell that a leaf reads switches
    // inside a trial (#383). c is the time each cell's regime turns on, so
    // only cell 2's does before the end, t = 2, at 0.125: a cell that reads
    // it grows by 1.875. H is held and read, and adds nothing.
    let on = (
        "on",
        json!(["cell"]),
        faq(json!({"op": "ifelse", "args": [{"op": ">", "args": ["t", ix("c", here())]}, 1, 0]})),
    );
    let h = (
        "H",
        json!(["cell"]),
        faq(json!({"op": "*", "args": [ix("c", here()), 1e-3]})),
    );
    let trials = json!({
        "subcycle": {"leaf": "relax", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
            "control": {"dt_scope": "global"}},
        "tolerance": {"reltol": 1e-4, "abstol": 1e-8,
            "hold": ["Box.on", "Box.H"], "locate": ["Box.on"]}
    });
    let after_next = json!({"op": "min", "args": [{"op": "+", "args": ["i", 2]}, 4]});
    let read = |i: Value| ix("on", i);
    // On which cells' regimes each cell's rate depends: `readers` see cell
    // 2's switch, and `split` have their trial ended by it. Both arms of a
    // branch count as read, so a switch in the one not taken splits too.
    let branch = json!({"op": "ifelse", "args":
        [{"op": "<", "args": ["t", 10.0]}, read(here()), read(json!(2))]});
    for (case, regime, held, readers, split) in [
        ("on next", read(next(4)), here(), &[1][..], 1),
        ("on next but one", read(after_next), here(), &[], 0),
        ("on own, H next", read(here()), next(4), &[2], 1),
        ("on at cell 2", read(json!(2)), here(), &[1, 2, 3, 4], 4),
        ("both own", read(here()), here(), &[2], 1),
        ("arm not taken", branch, here(), &[2], 4),
    ] {
        let rate = json!({"op": "+", "args": [regime,
            {"op": "*", "args": [0.0, ix("H", held)]}]});
        let observeds = [on.clone(), h.clone()];
        let dir = inputs(
            case,
            rate,
            &observeds,
            &[10.0, 0.125, 10.0, 10.0],
            trials.clone(),
        );
        let mut spec = load(case, &dir, &[]);
        let ran = record_threads(&mut spec);
        for threads in [1, 4] {
            spec.set_threads(threads);
            ran.lock().unwrap().clear();
            let before = locate_stats().0;
            let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
            assert_eq!(locate_stats().0 - before, split, "{case}: trials located");
            let ran = ran.lock().unwrap().len();
            assert_eq!(ran > 1, threads > 1, "{case}: groups ran on {ran} threads");
            let end = &run.outputs.last().unwrap().1;
            for (i, x) in (1..).zip(end) {
                let grown = if readers.contains(&i) { 1.875 } else { 0.0 };
                let right = f64::from(i) + grown;
                assert!((x - right).abs() < 2e-4, "{case}, cell {i}: {end:?}");
            }
        }
        let samples = group_samples(&spec);
        assert_scope(case, &samples["switching_values"], false);
    }

    // A regime that only a held regime's definition reads is located without
    // being held (D228): at the group's cells and at those whose held
    // regimes it reads. Its switch ends the trial even where, above a
    // threshold of 5, the held regime never changes.
    let flag = ("flag", json!(["cell"]), on.2.clone());
    for (case, at, threshold, reader, split) in [
        ("flag own", here(), 0.5, 2, 1),
        ("flag next", next(4), 0.5, 1, 2),
        ("flag own, held regime unchanged", here(), 5.0, 0, 1),
        ("flag next, held regime unchanged", next(4), 5.0, 0, 2),
    ] {
        let mut trials = trials.clone();
        trials["tolerance"]["hold"] = json!(["Box.on"]);
        trials["tolerance"]["locate"] = json!(["Box.on", "Box.flag"]);
        let above = json!({"op": ">", "args": [ix("flag", here()), threshold]});
        let through = (
            "on",
            json!(["cell"]),
            faq(json!({"op": "ifelse", "args": [above, 1, 0]})),
        );
        let dir = inputs(
            case,
            read(at),
            &[flag.clone(), through],
            &[10.0, 0.125, 10.0, 10.0],
            trials,
        );
        let spec = load(case, &dir, &[]);
        let before = locate_stats().0;
        let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert_eq!(locate_stats().0 - before, split, "{case}: trials located");
        let end = &run.outputs.last().unwrap().1;
        for (i, x) in (1..).zip(end) {
            let right = f64::from(i) + if i == reader { 1.875 } else { 0.0 };
            assert!((x - right).abs() < 2e-4, "{case}, cell {i}: {end:?}");
        }
    }
}

/// The threads that evaluate a switching document, each evaluation long
/// enough for the other threads to take a group.
struct Recorded {
    doc: Arc<dyn FrozenEval>,
    ran: Arc<Mutex<HashSet<ThreadId>>>,
}

impl FrozenEval for Recorded {
    fn values(&self, x: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        self.doc.values(x, p, t)
    }
    fn values_held(
        &self,
        held: &HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
    ) -> Result<ValuesWithResidual, String> {
        self.ran.lock().unwrap().insert(std::thread::current().id());
        std::thread::sleep(std::time::Duration::from_millis(2));
        self.doc.values_held(held, x, residual, p, t)
    }
    fn regime_elements(
        &self,
        reads: &[RegimeReads],
        of: &[usize],
    ) -> Option<(Arc<HeldElements>, bool)> {
        self.doc.regime_elements(reads, of)
    }
    fn has_jacobian(&self) -> bool {
        false
    }
    fn jacobian(&self, _: &[f64], _: &[f64], _: f64) -> Result<Entries, String> {
        unreachable!()
    }
    fn jacobian_at(&self, _: &[f64], _: &[Vec<f64>], _: &[f64], _: f64) -> Result<Entries, String> {
        unreachable!()
    }
    fn names(&self) -> &[String] {
        self.doc.names()
    }
}

/// Records the threads that run the groups of the schedule's first node.
fn record_threads(spec: &mut RunSpec<f64>) -> Arc<Mutex<HashSet<ThreadId>>> {
    let ran: Arc<Mutex<HashSet<ThreadId>>> = Arc::default();
    let SNode::Sequence { children, .. } = &mut spec.schedule.root else {
        panic!("expected a sequence");
    };
    let SNode::GroupedSubcycle {
        tolerance: Some(tol),
        ..
    } = &mut children[0]
    else {
        panic!("expected a grouped subcycle under tolerance");
    };
    let locate = tol.locate.as_mut().unwrap();
    locate.doc = Arc::new(Recorded {
        doc: locate.doc.clone(),
        ran: ran.clone(),
    });
    ran
}
