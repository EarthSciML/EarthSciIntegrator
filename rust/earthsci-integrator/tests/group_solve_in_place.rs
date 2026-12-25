//! A solve in a subcycle's group works on the model state in place and holds
//! its frozen observeds at the group's elements only (spec/methods.md
//! §18.5), so its cost does not grow with the domain: no copy the length of
//! the domain is made in it, and it gives what the solve of the same
//! unknowns over whole-domain copies gives, bit for bit.
//!
//! The profile that counts the copies is the process's, so this file holds
//! one test that switches it on.

use earthsci_integrator::algebraic::{run_solve, Residual};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator::Scalar;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// The solve of the fixture's run config `case` in a grouped subcycle, one
/// cell per group, with its method changed by `change`.
fn grouped<T: Scalar>(
    name: &str,
    (fixture, case): (&str, &str),
    shape: impl FnOnce(&mut Value),
    change: impl FnOnce(&mut Value),
) -> RunSpec<T> {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures")
        .join(fixture);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("group_solve_in_place")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(from.join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(from.join(rc["model"].as_str().unwrap())).unwrap())
            .unwrap();
    shape(&mut model);
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    rc["axes"] = json!({"horizontal": [], "vertical": "cell"});
    change(&mut rc["schedule"]["method"]);
    rc["schedule"] = json!({
        "subcycle": rc["schedule"].clone(),
        "group": ["cell"],
        "limits": [{"max": 1}],
    });
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap();
    // D307 reserves Float32 plan execution for tests of solver internals.
    let load = load_plan::<T>;
    #[cfg(feature = "field-work-test")]
    let load: fn(&Path) -> _ = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        |dir| earthsci_integrator::planned::load_field_work_plan::<T>(dir, &Default::default())
    } else {
        load
    };
    let lp = load(&out).unwrap();
    RunSpec::<T>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap()
}

const BINS: usize = 8;

/// The `box_relax_group` model, `[cell, salt]`, given the shape of the
/// aerosol column's equilibrium solve: its solids are `[lev, bin, salt]`
/// with 8 size bins, its groups are the levels and its relaxation is grouped
/// by `["lev", "bin"]`, so that one group's solve has 8 relaxation cells of
/// several unknowns each, which stop at different passes, and a `last_pass`
/// target with an element per bin.
fn with_bins(model: &mut Value) {
    fn add_bin(v: &mut Value) {
        match v {
            Value::Array(a) => {
                let n = a.len();
                if n >= 2 && a[n - 2] == json!("i") && a[n - 1] == json!("j") {
                    a.insert(n - 1, json!("b"));
                } else if a[..] == [json!("cell"), json!("salt")] {
                    a.insert(1, json!("bin"));
                }
                a.iter_mut().for_each(add_bin);
            }
            Value::Object(o) => {
                if let Some(ranges) = o.get_mut("ranges").and_then(Value::as_object_mut) {
                    if ranges.contains_key("j") {
                        ranges.insert("b".into(), json!({"from": "bin"}));
                    }
                }
                o.values_mut().for_each(add_bin);
            }
            _ => {}
        }
    }
    model["index_sets"]["bin"] = json!({"kind": "interval", "size": BINS});
    let salt = &mut model["models"]["Salt"];
    add_bin(salt);
    for name in ["T", "K", "E0"] {
        // Each bin a multiple of the fixture's values, so that the bins
        // take different numbers of passes.
        let old = salt["variables"][name]["default"].clone();
        let scale = |b: usize| if name == "K" { 1.0 + b as f64 } else { 1.0 };
        let cell = |c: usize| -> Value {
            (0..BINS)
                .map(|b| {
                    (0..2)
                        .map(|s| old[c][s].as_f64().unwrap() * scale(b))
                        .collect::<Value>()
                })
                .collect()
        };
        salt["variables"][name]["default"] = (0..2).map(cell).collect();
    }
    let per_bin = |expr: Value| {
        json!({
            "op": "faq", "output_idx": ["i", "b"], "args": [],
            "ranges": {"i": {"from": "cell"}, "b": {"from": "bin"}}, "expr": expr
        })
    };
    let liquid = |s: usize| json!({"op": "index", "args": ["L", "i", "b", s]});
    salt["variables"]["w"] = json!({"type": "unknown", "shape": ["cell", "bin"]});
    salt["variables"]["W"] =
        json!({"type": "unknown", "shape": ["cell", "bin"], "default": vec![vec![0.0; BINS]; 2]});
    let equations = salt["equations"].as_array_mut().unwrap();
    equations.push(json!({
        "lhs": "w", "rhs": per_bin(json!({"op": "+", "args": [liquid(1), liquid(2)]}))
    }));
    equations.push(json!({"lhs": {"op": "D", "args": ["W"], "wrt": "t"}, "rhs": 0.0}));
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Runs `spec` and checks each group's record against the same group's solve
/// over a copied state outside any cell scope, which evaluates the documents
/// over the whole domain and holds every element.
fn agrees_with_whole_domain_solves<T: Scalar>(spec: &RunSpec<T>, recovered: &[&[&str]]) {
    let (u0, p) = (spec.u0(), &spec.problem.p);
    let run = spec.forward_with_history(&u0, p).unwrap();
    let uf: Vec<_> = u0.iter().map(|x| x.to_f64()).collect();
    let records: Vec<_> = run
        .tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Solve {
                z,
                iterations,
                recover,
                last_pass,
                ..
            } => Some((z, iterations, recover, last_pass)),
            _ => None,
        })
        .collect();
    assert_eq!(records.len(), spec.schedule.solves.len());
    assert_eq!(records.len(), recovered.len(), "one solve per cell");
    for (cell, ((z, iterations, recover, last_pass), s)) in
        records.into_iter().zip(&spec.schedule.solves).enumerate()
    {
        let r = Residual {
            ops: &s.ops,
            dofs: &s.info.dofs,
            u: &uf,
            t: 0.0,
            team: None,
        };
        fn require_sync(_: &impl Sync) {}
        require_sync(&r);
        let whole = run_solve(
            &r, &s.info, p, &s.pnames, &s.method, &s.initial, &s.initial, &s.id,
        )
        .unwrap();
        assert!(whole.ok, "cell {cell}");
        assert_eq!(bits(z), bits(&whole.z), "cell {cell}");
        assert_eq!((*iterations, recover), (whole.iterations, &whole.recover));
        assert_eq!(recover, recovered[cell], "cell {cell}");
        // The record holds the group's elements of the target only.
        match &whole.last_pass[..] {
            [] => assert!(last_pass.is_empty()),
            [w] => {
                // The cell is each target's first axis.
                let cells = recovered.len();
                let own: Vec<f64> = w[cell..].iter().step_by(cells).copied().collect();
                assert_eq!(last_pass.len(), w.len() / cells);
                assert_eq!(bits(last_pass), bits(&own));
            }
            _ => unreachable!("one target"),
        }
    }
    // The solves put back every trial value they wrote before the solution
    // was set, so the run on threads, whose groups share nothing, agrees.
    spec.set_threads(2);
    let threaded = spec.forward(&u0, p).unwrap();
    spec.set_threads(1);
    assert_eq!(run.outputs, threaded.outputs);

    spec.set_lanes(4);
    spec.set_lockstep_nodes(true);
    spec.set_min_lockstep_lanes(2);
    let lanes = spec.forward_with_history(&u0, p).unwrap();
    spec.set_lanes(1);
    spec.set_lockstep_nodes(false);
    assert_eq!(run.outputs, lanes.outputs);
}

#[test]
fn a_groups_solve_copies_nothing_the_length_of_the_domain() {
    let last = ("box_relax_last", "last");
    let relax = grouped::<f64>("relax", last, |_| {}, |_| {});
    // Two passes do not converge cells 1 and 3; the ladder goes back to the
    // initial values and then to the warm start, which the trial iterates
    // written into the state must not have changed.
    let recover = |m: &mut Value| {
        m["maxiter"] = json!(2);
        m["recover"] = json!([
            "revert_warm_start",
            {"method": {"newton": {}, "maxiter": 50}}
        ]);
    };
    let recovering = grouped::<f64>("recover", last, |_| {}, recover);
    // The shape of the aerosol column's solve: a pass after some bins have
    // stopped evaluates the others alone, into the values the group holds.
    let bin_method = |m: &mut Value| {
        m["relax"]["group"] = json!(["cell", "bin"]);
        m["relax"]["last_pass"] = json!({"Salt.W": "Salt.w"});
        m["on_maxiter"] = json!("accept");
    };
    let bin_case = ("box_relax_group", "grouped");
    let bins = grouped::<f64>("bins", bin_case, with_bins, bin_method);
    #[cfg(feature = "field-work-test")]
    let bins_f32 = grouped::<f32>("bins_f32", bin_case, with_bins, bin_method);
    let stiff = grouped::<f64>(
        "stiff",
        ("toy_picard_roots", "underrelax_frozen"),
        |_| {},
        |m| {
            m["scale"] = json!({"Picard.z": "Picard.c"});
        },
    );
    let mut faces = grouped::<f64>(
        "faces",
        ("toy_picard_roots", "l1_by_face"),
        |_| {},
        |m| {
            m["converged"]["tol"] = json!(0.145);
        },
    );
    let face_u0 = faces.u0();
    let first_iterations = |spec: &RunSpec<f64>| {
        spec.forward_with_history(&face_u0, &spec.problem.p)
            .unwrap()
            .tape
            .records
            .iter()
            .find_map(|r| match r {
                TapeRecord::Solve { iterations, .. } => Some(*iterations),
                _ => None,
            })
    };
    // The first cell starts with ν = [1, 1] and reaches [1.0625, 1.25].
    // Its relative change across the two faces exceeds 0.145 on pass one.
    assert_eq!(first_iterations(&faces), Some(2));
    for s in &bins.schedule.solves {
        let cells = s.info.relax_cells.as_ref().expect("evaluated at cells");
        assert_eq!(cells.0.n_cells(), BINS);
        assert_eq!(s.info.dofs.len(), 2 * BINS);
    }
    let ladder: &[&str] = &["revert_warm_start", "method"];
    agrees_with_whole_domain_solves(&relax, &[&[], &[], &[]]);
    agrees_with_whole_domain_solves(&recovering, &[ladder, &[], ladder]);
    agrees_with_whole_domain_solves(&bins, &[&[], &[]]);

    #[cfg(feature = "field-work-test")]
    agrees_with_whole_domain_solves(&bins_f32, &[&[], &[]]);
    agrees_with_whole_domain_solves(&stiff, &[&["underrelax_frozen"][..]; 4]);

    let check = |name, run: &dyn Fn()| {
        profile::reset();
        profile::set_enabled(true);
        run();
        profile::set_enabled(false);
        let solves = profile::report()["solves"].as_array().map_or(0, Vec::len);
        assert!(solves > 0, "{name}: the profile saw the solves");
        assert_eq!(profile::domain_copies(), [], "{name}");
        if matches!(name, "bins" | "bins_f32") {
            let report = profile::report();
            let sum = |key: &str| -> u64 {
                let solves = report["solves"].as_array().unwrap();
                solves.iter().filter_map(|s| s[key].as_u64()).sum()
            };
            let (passes, blocks) = (sum("iterations"), sum("blocks_iterated"));
            assert!(
                passes > 0 && blocks < BINS as u64 * passes,
                "some passes take fewer than all bins: {blocks} in {passes}"
            );
        }
    };
    for (name, spec) in [
        ("relax", &relax),
        ("recover", &recovering),
        ("bins", &bins),
        ("stiff", &stiff),
        ("faces", &faces),
    ] {
        check(name, &|| {
            spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        });
    }
    #[cfg(feature = "field-work-test")]
    check("bins_f32", &|| {
        bins_f32
            .forward(&bins_f32.u0(), &bins_f32.problem.p)
            .unwrap();
    });

    // The same first pass reduces both faces into a single cell slice, for
    // a relative change of 0.3125 / 2.3125, below the tolerance.
    for s in &mut faces.schedule.solves {
        s.method.rel_norm = Some((1, 2));
    }
    assert_eq!(first_iterations(&faces), Some(1), "rerun with l1_by cell");
}
