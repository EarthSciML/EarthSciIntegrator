//! A step of a run asks the allocator for nothing once the run has started
//! (EarthSciML/EarthSciIntegrator#547): what a step works in is kept from the
//! steps before. That is the rule this file is for. [`STILL_ALLOCATE`] lists
//! the parts of the runtime that do not follow it yet, each with the calls it
//! may make in a step. The list only gets shorter: a part leaves it when its
//! buffers are kept. The test fails when a part makes more calls than it may,
//! and when a function that is not listed makes any.
//!
//! A call is attributed by its backtrace, so the runtime carries no marks for
//! this. The calls are counted by this program's allocator, on the thread that
//! runs the test, so this file holds one test.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{load_lifted_plan_files, LiftedSpec, StepCells};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;

/// A part of the runtime, the calls it may make in a step of the test's two
/// columns with substeps of a given size and with substeps found by trials,
/// and its functions that make them.
type Part = (&'static str, [usize; 2], &'static [&'static str]);

const STILL_ALLOCATE: &[Part] = &[
    (
        "the records of a step: active sets, and the paths that name its nodes",
        [1998, 5746],
        &[
            "algebraic::active_sets",
            "leaf::LeafSpec::accept",
            "schedule::Exec::merge_groups",
            "schedule::Exec::path",
        ],
    ),
    (
        "the solves' working vectors",
        [4984, 25512],
        &[
            "algebraic::AlgebraicInfo::values_by",
            "algebraic::Evals::g",
            "algebraic::Evals::keep",
            "algebraic::Evals::vals",
            "algebraic::InPlace::new",
            "algebraic::proj",
            "algebraic::run_solve_with_entries",
            "algebraic::solve_from",
            "algebraic::start_solve",
            "algebraic::AlgebraicInfo::elems",
            "algebraic::Blocks::new",
            "algebraic::SolveResidual::g",
            "algebraic::attempt",
            "algebraic::reform",
            "algebraic::unknown_sizes",
            "schedule::Exec::solve_initial",
            "solve_lanes::run_lanes",
        ],
    ),
    (
        "the values a solve holds fixed",
        [984, 5328],
        &["planned::PlannedFrozen::values_held"],
    ),
    (
        "the entries of a solve's Jacobian",
        [312, 1584],
        &[
            "algebraic::add_entries",
            "planned::PlannedOperator::scoped_entries",
        ],
    ),
    (
        "matrices and factors",
        [1864, 9552],
        &[
            "algebraic::block_matrices",
            "algebraic::linsolve",
            "solvers::linalg::DenseLu::factor",
            "solvers::linalg::DenseLu::factor_impl",
            "solvers::linalg::DenseLu::new",
            "solvers::linalg::SolveBuffer::solve",
        ],
    ),
    (
        "the requests of shared calls",
        [132, 0],
        &["lanes::CellLanes::scatter_values", "lanes::Inputs::new"],
    ),
    (
        "other evaluation of documents",
        [1724, 2840],
        &[
            "leaf::dof_runs",
            "planned::Document::scoped_write_runs",
            "planned::wide::WideDoc::evaluate",
            "planner::numeric::Program::lane_plan",
        ],
    ),
    (
        "forcing, leaf and handed-on values",
        [128, 0],
        &["handed::Binding::values", "handed::open"],
    ),
    (
        "the lanes' lists, and a column's scope in a step",
        [892, 16],
        &[
            "lifted::LiftedSpec::advance",
            "planned::ParamCache::new",
            "planned::ParamContext::clone",
            "planned::ParamScope::context",
            "planned::ParamScope::enter_all",
            "planned::ScopeShared::default",
            "schedule::RunSpec::macro_step_columns",
            "schedule::lockstep::direct::Lanes::evaluate",
            "schedule::lockstep::direct::Lanes::evaluate_leaf",
            "schedule::lockstep::direct::direct_batch",
            "schedule::lockstep::direct::leaf_docs",
        ],
    ),
    (
        "trials, groups and the schedule",
        [332, 3642],
        &[
            "leaf::EstimateRhs::add_rhs",
            "leaf::LeafSpec::gather",
            "schedule::Exec::exec",
            "schedule::Exec::exec_child",
            "schedule::Exec::first_pair",
            "schedule::Exec::group_doubling",
            "schedule::Exec::group_limited",
            "schedule::Exec::groups_parallel",
            "schedule::Exec::run_group",
            "solvers::initdt::initial_dt",
        ],
    ),
    (
        "EarthSciAST's evaluations",
        [256, 128],
        &["earthsci_ast::simulate_array::range::cells::CellProgram::lane_slots"],
    ),
];

struct Counting;

thread_local! {
    /// Whether the calls of this thread are counted.
    static COUNTED: Cell<bool> = const { Cell::new(false) };
    /// The calls of the step being taken, by the function that made them.
    static CALLS: RefCell<BTreeMap<String, usize>> = const { RefCell::new(BTreeMap::new()) };
}

fn count() {
    if COUNTED.try_with(|c| c.replace(false)).unwrap_or(false) {
        if let Some(caller) = caller(&Backtrace::force_capture().to_string()) {
            CALLS.with(|c| *c.borrow_mut().entry(caller).or_default() += 1);
        }
        COUNTED.with(|c| c.set(true));
    }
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
/// its path without closures and type parameters. `None` inside the repeated
/// evaluations by which a debug build checks a shared call's results.
fn caller(trace: &str) -> Option<String> {
    let frames = trace.lines().filter_map(|l| {
        let (n, name) = l.trim_start().split_once(": ")?;
        n.parse::<usize>().ok()?;
        ["earthsci_integrator", "earthsci_ast"]
            .iter()
            .any(|c| name.trim_start_matches('<').starts_with(c))
            .then(|| plain(name))
    });
    let frames: Vec<String> = frames.collect();
    if let Some(check) = frames.iter().position(|f| f.ends_with("::take_served")) {
        let checks = |f: &String| f.ends_with("::eval_at_scope") || f.ends_with("::matches");
        if frames[..check].iter().any(checks) {
            return None;
        }
    }
    let innermost = frames.into_iter().next().unwrap_or("none".into());
    // `earthsci_integrator::a` as `a`, `earthsci_integrator_solvers::a` as `solvers::a`.
    let own = innermost.strip_prefix("earthsci_integrator");
    let own = own.map(|f| f.trim_start_matches([':', '_']).to_string());
    Some(own.unwrap_or(innermost))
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
/// each of its levels; an unknown found by Newton's method, and one whose three
/// elements in a level all end at their bound; and three quantities that read
/// the salt's `q`, which the plan hands on from the first to the second.
fn column() -> Value {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax/model.esm");
    let mut m: Value = serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
    let ix = |x: &str| json!({"op": "index", "args": [x, "i"]});
    let cell = |e: Value| {
        json!({"op": "faq", "output_idx": ["i"], "args": [],
               "ranges": {"i": {"from": "cell"}}, "expr": e})
    };
    m["index_sets"]["cell"]["size"] = json!(LEVELS);
    m["index_sets"]["part"] = json!({"kind": "interval", "size": 3});
    let salt = &mut m["models"]["Salt"];
    for v in salt["variables"].as_object_mut().unwrap().values_mut() {
        if let Some(Value::Array(a)) = v.get_mut("default") {
            *a = a.iter().cycle().take(LEVELS).cloned().collect();
        }
    }
    salt["variables"]["supply"] = json!({"type": "parameter", "default": 0.1});
    for (x, start) in [("X", 1.0), ("Y", 2.0), ("C", 0.0)] {
        salt["variables"][x] = json!({"type": "unknown", "shape": ["cell"], "default": start});
    }
    salt["variables"]["q"] = json!({"type": "unknown", "shape": ["cell"]});
    let equations = salt["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "q", "rhs": cell(json!({"op": "*", "args": [
        ix("K"), {"op": "+", "args": [1.0, ix("C")]}]}))}));
    let rates = [
        ("X", json!({"op": "*", "args": [-0.5, ix("q"), ix("X")]})),
        ("Y", json!({"op": "*", "args": [-0.25, ix("q"), ix("Y")]})),
        ("C", json!({"op": "*", "args": ["supply", ix("q")]})),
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
const COLUMNS: usize = 2;
const STEPS: usize = 2;

/// The column lifted over `x`. Every level takes its own substeps: of a fixed
/// size (`limits` alone), or of sizes found by trials against a `tolerance`.
fn run_config(tolerance: bool) -> Value {
    let leaf = |op: &str| json!({"leaf": op, "alg": "ForwardEuler", "dt": "step", "control": {"dt_scope": "global"}});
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
        "limits": [{"max": if tolerance { 1.0 } else { 0.5 }}]
    });
    if tolerance {
        groups["tolerance"] = json!({"reltol": 0.5, "abstol": 0.1});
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

/// The most calls of each function in a step after the first, `chunk` columns
/// at a time.
fn calls(spec: &mut LiftedSpec<f64>, chunk: usize) -> BTreeMap<String, usize> {
    spec.set_chunk(chunk);
    let inputs = spec.step_inputs(&["Salt.supply".to_string()]).unwrap();
    let mut most: BTreeMap<String, usize> = BTreeMap::new();
    let mut ended = |step: usize| {
        COUNTED.with(|c| c.set(false));
        for (f, n) in CALLS.with(|c| std::mem::take(&mut *c.borrow_mut())) {
            let m = most.entry(f).or_default();
            *m = n.max(*m);
        }
        COUNTED.with(|c| c.set(step > 0 && step < STEPS));
    };
    let run = spec.run_with(
        &inputs,
        // Asked for the values of a chunk just before the chunk's step.
        |at: &StepCells, rows| {
            if at.cells.start == 0 {
                ended(at.step);
            }
            rows.fill(0.1);
            Ok(())
        },
        |_, _, _| Ok(()),
    );
    run.unwrap();
    ended(STEPS);
    most
}

// An optimized build inlines the functions the calls are attributed to.
#[cfg_attr(not(debug_assertions), ignore = "needs an unoptimized build")]
#[test]
fn a_step_allocates_only_in_the_parts_still_listed() {
    for tolerance in [false, true] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("step_allocations")
            .join(if tolerance { "tolerance" } else { "limits" });
        std::fs::create_dir_all(&dir).unwrap();
        let host = json!({
            "esm": "2.6.0", "metadata": {"name": "Host"},
            "index_sets": {
                "cell": {"kind": "interval", "size": LEVELS},
                "part": {"kind": "interval", "size": 3},
                "x": {"kind": "interval", "size": COLUMNS}
            },
            "models": {"Salt": {"ref": "./column.esm", "model": "Salt", "lift_over": ["x"]}}
        });
        let files = [
            ("column.esm", column()),
            ("host.esm", host),
            ("run.json", run_config(tolerance)),
        ];
        for (name, v) in files {
            std::fs::write(dir.join(name), serde_json::to_vec(&v).unwrap()).unwrap();
        }
        let files = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .files()
            .unwrap();
        let loaded = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let mut spec = LiftedSpec::new(loaded, Some(&[STEPS as f64])).unwrap();
        for chunk in [1, COLUMNS] {
            let what = format!(
                "substeps {}, {chunk} columns at a time",
                ["of a given size", "found by trials"][usize::from(tolerance)]
            );
            let made = calls(&mut spec, chunk);
            println!("{what}: {} calls in a step", made.values().sum::<usize>());
            check(&what, usize::from(tolerance), made);
        }
    }
}

/// Holds the calls `made` against the list.
fn check(what: &str, substeps: usize, mut made: BTreeMap<String, usize>) {
    let mut wrong = Vec::new();
    for (part, most, functions) in STILL_ALLOCATE {
        let most = most[substeps];
        let of: Vec<_> = (functions.iter())
            .filter_map(|f| made.remove_entry(*f))
            .collect();
        let n: usize = of.iter().map(|(_, n)| n).sum();
        println!("{n:7} of {most:6} {part}");
        if n > most {
            wrong.push(format!("{part}: {n} calls, and it may make {most}: {of:?}"));
        }
    }
    for (f, n) in made {
        wrong.push(format!("{f} makes {n} calls and is not listed"));
    }
    assert!(wrong.is_empty(), "{what}:\n{}", wrong.join("\n"));
}
