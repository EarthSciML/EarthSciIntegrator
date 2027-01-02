//! A step of a run asks the allocator for nothing once the run has started
//! (EarthSciML/EarthSciIntegrator#547): what a step works in is kept from the
//! steps before. That is the rule this file is for. [`STILL_MADE`] is how many
//! calls a step still makes. Whoever removes some lowers it, until it is zero.
//!
//! What is held is the number of calls alone. It does not depend on how the
//! compiler names or inlines functions. When a step makes too many, the test
//! takes the steps again and prints the functions that made the calls, by
//! their backtraces: a help to find them, which varies with the build.
//!
//! The calls are counted by this program's allocator, on the thread that runs
//! the test, so this file holds one test.

use earthsci_integrator::debug_checks;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{
    load_lifted_plan_files_with_array_inputs, LiftedSpec, StepCells,
};
use earthsci_integrator::schedule::locate_stats;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;

/// The most calls of a step after the first, for each of [`Substeps`], with one
/// column at a time and with all of them together.
const STILL_MADE: [[usize; 2]; 4] = [[3329, 3233], [7818, 7724], [15775, 15637], [22220, 22174]];

/// How the levels' substeps are made.
#[derive(Clone, Copy, PartialEq)]
enum Substeps {
    /// Of a size that a limit gives.
    Given,
    /// Found by trials, with explicit leaves: each level runs its own.
    Trials,
    /// Found by trials, with Rosenbrock leaves that keep the trial's Jacobian,
    /// as the gas-aerosol exchange of a real column: the only leaves whose
    /// levels can share the calls of their trials.
    RosenbrockTrials,
    /// The same, and the trials find where a regime changes, as those of that
    /// exchange do.
    LocatedTrials,
}

impl Substeps {
    fn rosenbrock(self) -> bool {
        matches!(self, Self::RosenbrockTrials | Self::LocatedTrials)
    }
}

struct Counting;

thread_local! {
    /// Whether the calls of this thread are counted.
    static COUNTED: Cell<bool> = const { Cell::new(false) };
    /// The calls of the step being taken.
    static CALLS: Cell<usize> = const { Cell::new(0) };
    /// Those calls by the function that made them, where they are asked for.
    static CALLERS: RefCell<Option<BTreeMap<String, usize>>> = const { RefCell::new(None) };
}

fn count() {
    // The evaluations by which a debug build checks others are no part of a step.
    if debug_checks::running() || !COUNTED.try_with(|c| c.replace(false)).unwrap_or(false) {
        return;
    }
    CALLS.with(|c| c.set(c.get() + 1));
    CALLERS.with(|c| {
        if let Some(callers) = &mut *c.borrow_mut() {
            let caller = caller(&Backtrace::force_capture().to_string());
            *callers.entry(caller).or_default() += 1;
        }
    });
    COUNTED.with(|c| c.set(true));
}

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(at, layout, size)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The innermost function of these crates or of EarthSciAST in `trace`, as
/// its path without closures and type parameters.
fn caller(trace: &str) -> String {
    let mut frames = trace.lines().filter_map(|l| {
        let (n, name) = l.trim_start().split_once(": ")?;
        n.parse::<usize>().ok()?;
        ["earthsci_integrator", "earthsci_ast"]
            .iter()
            .any(|c| name.trim_start_matches('<').starts_with(c))
            .then(|| plain(name))
    });
    frames.next().unwrap_or("none of ours".into())
}

/// `<a::B<C> as d::E>::f::{{closure}}` as `a::B::f`.
fn plain(name: &str) -> String {
    let (mut out, mut depth) = (String::new(), 0);
    let name = match name.strip_prefix('<') {
        Some(rest) => {
            // The type of an `impl`, then what follows its closing bracket.
            let mut open = 1;
            let end = rest.char_indices().find(|&(i, c)| {
                open += match c {
                    '<' => 1,
                    '>' if !rest[..i].ends_with('-') => -1,
                    _ => 0,
                };
                open == 0
            });
            let end = end.map_or(rest.len(), |(i, _)| i);
            let ty = rest[..end].split(" as ").next().unwrap_or_default();
            format!("{ty}{}", rest.get(end + 1..).unwrap_or_default())
        }
        None => name.to_string(),
    };
    for c in name.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    // A closure is `{{closure}}` or `{closure#0}`, by the compiler's version.
    let parts = out
        .split("::")
        .filter(|p| !p.is_empty() && !p.starts_with('{'));
    parts.collect::<Vec<_>>().join("::")
}

/// The column: a salt that relaxes to its equilibrium with a bounded solid in
/// each of its levels; an unknown found by Newton's method, and one whose
/// `PARTS` elements in a level all end at their bound; and three quantities
/// that read the same `HANDED` values, which the plan hands on from the first
/// to the second. Two of them also read an array that each step is given, one
/// by itself and one through a value of it alone, which the plan keeps. Where
/// trials locate a regime, Y's rate also depends on which side of a mark X is,
/// which changes in each step in some levels and never in others.
fn column(substeps: Substeps) -> Value {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax/model.esm");
    let mut m: Value = serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
    let ix = |x: &str| json!({"op": "index", "args": [x, "i"]});
    let cell = |e: Value| {
        json!({"op": "faq", "output_idx": ["i"], "args": [],
               "ranges": {"i": {"from": "cell"}}, "expr": e})
    };
    m["index_sets"]["cell"]["size"] = json!(LEVELS);
    m["index_sets"]["part"] = json!({"kind": "interval", "size": PARTS});
    let salt = &mut m["models"]["Salt"];
    for v in salt["variables"].as_object_mut().unwrap().values_mut() {
        if let Some(Value::Array(a)) = v.get_mut("default") {
            *a = a.iter().cycle().take(LEVELS).cloned().collect();
        }
    }
    salt["variables"]["supply"] =
        json!({"type": "parameter", "shape": ["cell"], "default": vec![0.1; LEVELS]});
    salt["variables"]["gain"] = json!({"type": "unknown", "shape": ["cell"]});
    for (x, start) in [("X", 1.0), ("Y", 2.0), ("C", 0.0)] {
        salt["variables"][x] = json!({"type": "unknown", "shape": ["cell"], "default": start});
    }
    let shared: Vec<String> = (0..HANDED).map(|n| format!("q{n}")).collect();
    for q in &shared {
        salt["variables"][q] = json!({"type": "unknown", "shape": ["cell"]});
    }
    if substeps == Substeps::LocatedTrials {
        let marks: Vec<f64> = (1..=LEVELS).map(|k| k as f64 / 10.0).collect();
        salt["variables"]["mark"] =
            json!({"type": "parameter", "shape": ["cell"], "default": marks});
        salt["variables"]["near"] = json!({"type": "unknown", "shape": ["cell"]});
    }
    let equations = salt["equations"].as_array_mut().unwrap();
    equations
        .push(json!({"lhs": "gain", "rhs": cell(json!({"op": "*", "args": [2.5, ix("supply")]}))}));
    for (n, q) in shared.iter().enumerate() {
        // Each another value, and their sum is K (1 + C).
        let share = (2 * n + 1) as f64 / (HANDED * HANDED) as f64;
        equations.push(json!({"lhs": q, "rhs": cell(json!({"op": "*", "args": [
            share, ix("K"), {"op": "+", "args": [1.0, ix("C")]}]}))}));
    }
    let q = json!({"op": "+", "args": shared.iter().map(|q| ix(q)).collect::<Vec<_>>()});
    let mut y_rate = json!({"op": "*", "args": [-1.0, ix("gain"), q, ix("Y")]});
    if substeps == Substeps::LocatedTrials {
        let above = json!({"op": ">", "args": [ix("X"), ix("mark")]});
        equations.push(json!({"lhs": "near", "rhs": cell(
            json!({"op": "ifelse", "args": [above, 1.0, 0.5]}))}));
        y_rate = json!({"op": "*", "args": [ix("near"), y_rate]});
    }
    let rates = [
        ("X", json!({"op": "*", "args": [-0.5, q, ix("X")]})),
        ("Y", y_rate),
        ("C", json!({"op": "*", "args": [ix("supply"), q]})),
    ];
    for (x, rate) in rates {
        equations.push(
            json!({"lhs": cell(json!({"op": "D", "args": [ix(x)], "wrt": "t"})), "rhs": cell(rate)}),
        );
    }
    // 0 = Z^3 - K, from the same guess at every substep.
    salt["variables"]["Z"] = json!({"type": "unknown", "shape": ["cell"], "default": 1.0});
    let cube = json!({"op": "*", "args": [ix("Z"), ix("Z"), ix("Z")]});
    let root = json!({"op": "-", "args": [cube, ix("K")]});
    let equations = salt["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": cell(root), "rhs": 0.0}));
    // 0 = B + K, whose root is below the bound: every element ends at it.
    salt["variables"]["B"] =
        json!({"type": "unknown", "shape": ["cell", "part"], "default": 1.0, "lb": 0.0});
    let b = json!({"op": "index", "args": ["B", "i", "k"]});
    salt["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"rhs": 0.0, "lhs": {
            "op": "faq", "output_idx": ["i", "k"], "args": [],
            "ranges": {"i": {"from": "cell"}, "k": {"from": "part"}},
            "expr": {"op": "+", "args": [b, ix("K")]}
        }}));
    m
}

/// Enough that the levels' substeps are taken together, as in a real column.
const LEVELS: usize = 8;
/// The elements of a level that end at their bound.
const PARTS: usize = 40;
/// The values that the quantities of a level share.
const HANDED: usize = 16;
const COLUMNS: usize = 2;
const STEPS: usize = 3;

/// The column lifted over `x`. Every level takes its own substeps: of a fixed
/// size (`limits` alone), or of sizes found by trials against a `tolerance`.
fn run_config(substeps: Substeps) -> Value {
    let leaf = |op: &str| {
        let mut leaf = json!({"leaf": op, "alg": "ForwardEuler", "dt": "step", "control": {"dt_scope": "global"}});
        if substeps.rosenbrock() {
            leaf["alg"] = json!("ROS2");
            leaf["linsolve"] = json!("dense_lu");
        }
        leaf
    };
    let mut groups = json!({
        "id": "levels",
        "subcycle": {"sequence": [
            leaf("dx"), leaf("dy"),
            {"solve": "salt", "unknowns": ["Salt.E"], "warm_start": "initial", "method": {
                "relax": {
                    "capacity": {"Salt.E": "Salt.L"}, "measure": {"Salt.E": "Salt.phi"},
                    "snap": {"Salt.E": "Salt.small"}, "stop": {"Salt.E": "Salt.full"}
                },
                "converged": {"residual": 0.01}, "maxiter": 80
            }},
            leaf("dc"),
            {"solve": "root", "unknowns": ["Salt.Z"], "warm_start": "initial", "method": {
                "newton": {}, "converged": {"residual": 1e-4}, "maxiter": 50
            }},
            {"solve": "bound", "unknowns": ["Salt.B"], "warm_start": "initial", "method": {
                "newton": {}, "converged": {"residual": 1e-4}, "maxiter": 50
            }}
        ]},
        "group": ["cell"],
        "limits": [{"max": if substeps == Substeps::Given { 0.5 } else { 1.0 }}]
    });
    match substeps {
        Substeps::Given => {}
        Substeps::Trials => groups["tolerance"] = json!({"reltol": 0.5, "abstol": 0.1}),
        Substeps::RosenbrockTrials => {
            groups["tolerance"] = json!({"reltol": 0.5, "abstol": 0.1, "reuse_jacobian": "trial"});
        }
        Substeps::LocatedTrials => {
            groups["tolerance"] = json!({
                "reltol": 0.5, "abstol": 0.1, "reuse_jacobian": "trial",
                "hold": ["Salt.near"], "locate": ["Salt.near"]
            });
        }
    }
    json!({
        "esm_integrator": "0.2.0", "model": "host.esm", "lifts": "recorded",
        "time": {"start": 0, "duration": STEPS},
        "operators": {
            "salt": {"select": {"variables": ["Salt.E"]}},
            "bound": {"select": {"variables": ["Salt.B"]}},
            "root": {"select": {"variables": ["Salt.Z"]}},
            "dx": {"select": {"variables": ["Salt.X"]}},
            "dy": {"select": {"variables": ["Salt.Y"]}},
            "dc": {"select": {"variables": ["Salt.C"]}}
        },
        "step": {"dt": 1},
        "schedule": groups
    })
}

/// Count one step between the first input callbacks of steps two and three.
/// When `named`, also report the functions that made the calls.
fn calls(
    spec: &mut LiftedSpec<f64>,
    chunk: usize,
    named: bool,
) -> (usize, BTreeMap<String, usize>) {
    spec.set_chunk(chunk);
    let inputs = spec.step_inputs(&["Salt.supply".to_string()]).unwrap();
    let mut measured = None;
    let mut next_step = 0;
    let run = spec.run_with(
        &inputs,
        // Asked for the values of a chunk just before the chunk's step.
        |at: &StepCells, rows| {
            if at.cells.start == 0 {
                assert_eq!(at.step, next_step);
                next_step += 1;
                if at.step == 1 {
                    CALLS.with(|c| c.set(0));
                    CALLERS.with(|c| c.replace(named.then(BTreeMap::new)));
                    COUNTED.with(|c| c.set(true));
                } else if at.step == 2 {
                    COUNTED.with(|c| c.set(false));
                    let callers = CALLERS.with(|c| c.take()).unwrap_or_default();
                    measured = Some((CALLS.with(Cell::get), callers));
                }
            }
            // Each step has other values, and the columns have the same.
            rows.fill(0.1 + 0.01 * at.step as f64);
            Ok(())
        },
        |_, _, _| Ok(()),
    );
    run.unwrap();
    measured.expect("missing complete step after warmup")
}

// An optimized build may leave out calls, so it has other numbers.
#[cfg_attr(not(debug_assertions), ignore = "needs an unoptimized build")]
#[test]
fn a_step_makes_no_more_allocator_calls_than_it_may() {
    let mut wrong = String::new();
    let kinds = [
        (Substeps::Given, "limits", "of a given size"),
        (Substeps::Trials, "tolerance", "found by trials"),
        (
            Substeps::RosenbrockTrials,
            "rosenbrock",
            "found by trials of Rosenbrock leaves",
        ),
        (
            Substeps::LocatedTrials,
            "located",
            "found by trials that locate a regime",
        ),
    ];
    for ((substeps, name, how), may_make) in kinds.into_iter().zip(STILL_MADE) {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("step_allocations")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let host = json!({
            "esm": "2.6.0", "metadata": {"name": "Host"},
            "index_sets": {
                "cell": {"kind": "interval", "size": LEVELS},
                "part": {"kind": "interval", "size": PARTS},
                "x": {"kind": "interval", "size": COLUMNS}
            },
            "models": {"Salt": {"ref": "./column.esm", "model": "Salt", "lift_over": ["x"]}}
        });
        let files = [
            ("column.esm", column(substeps)),
            ("host.esm", host),
            ("run.json", run_config(substeps)),
        ];
        for (name, v) in files {
            std::fs::write(dir.join(name), serde_json::to_vec(&v).unwrap()).unwrap();
        }
        let files = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .files()
            .unwrap();
        let loaded = load_lifted_plan_files_with_array_inputs::<f64>(
            &files,
            &DataOptions::default(),
            &["Salt.supply".to_string()],
        )
        .unwrap();
        let mut spec = LiftedSpec::new(loaded, Some(&[STEPS as f64])).unwrap();
        let (crossed, ..) = locate_stats();
        for (chunk, may) in [1, COLUMNS].into_iter().zip(may_make) {
            if substeps == Substeps::LocatedTrials {
                // Its levels share calls of a size that depends on the step:
                // the memory for each size is made when it is first met.
                calls(&mut spec, chunk, false);
            }
            let (made, _) = calls(&mut spec, chunk, false);
            let what = format!(
                "substeps {how}, {chunk} columns at a time: {made} calls in a step, and it may make {may}"
            );
            println!("{what}");
            if made > may {
                let (_, callers) = calls(&mut spec, chunk, true);
                let mut callers: Vec<_> = callers.into_iter().collect();
                callers.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                wrong += &format!("{what}. They are made by, as this build names them:\n");
                for (f, n) in callers {
                    wrong += &format!("{n:7} {f}\n");
                }
            }
        }
        let located = locate_stats().0 > crossed;
        assert_eq!(located, substeps == Substeps::LocatedTrials, "{how}");
    }
    assert!(wrong.is_empty(), "{wrong}");
}
