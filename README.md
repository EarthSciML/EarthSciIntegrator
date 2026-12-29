# EarthSciIntegrator

A time integrator for large-scale [EarthSciML](https://github.com/EarthSciML) `.esm` models. There is one written specification, implemented natively in **Julia** and in **Rust**. A shared
conformance suite checks each implementation against the other.

**Documentation:** <https://earthsci.dev/integrator/>.

> **Status: under development.** Both implementations include the core integrator
> methods, step-size control, operator-splitting combinators, the tape and discrete adjoints, and an integration planner, all tested on toy problems. Work is underway to scale to full size models.

## What it does

A **run configuration** (a JSON document) describes how to integrate a model:
- which operators make up the model's right-hand side;
- which method integrates each operator, and at what step size or tolerance;
- how the operators are split and subcycled;
- what to differentiate.

A **planner** reads the run configuration together with an `.esm` model. It infers each operator's
locality and Jacobian structure, and writes an inspectable, cacheable **plan**. The **runtime** runs the
plan forward and records a tape, and then optionally runs it backward to compute a discrete adjoint.

Design goals:
- **Methods:** explicit (ERK/SSP), Rosenbrock, SDIRK/ESDIRK, IMEX, and legacy fixed-step and
  split-explicit schemes. Nested nonlinear solves, with index-1 DAEs specified for later.
- **Structure-aware linear algebra by default:** batched block LU, banded column solves, and Krylov
  methods with block-Jacobi or ASM preconditioning. We must never form a dense Jacobian.
- **Operator splitting as a first-class schedule tree** (`leaf`, `sequence`, `strang`, `subcycle`, `map`,
  …) whose callbacks and tolerances actually propagate.
- **Discrete adjoints of whole simulations,** with respect to parameters, the initial state, gridded fields
  and forcing. Every nonlinear solve is differentiated through the implicit function theorem.
- **Partitioning owned by the integrator:** by operator locality (pointwise, column, stencil, global),
  over threads and MPI. Results are bitwise reproducible for a fixed decomposition.
- **Mixed precision per leaf:** f16/bf16 through f64, with time, norms and reductions always in f64.

In Julia, the library uses the SciMLBase interfaces. It uses OrdinaryDiffEq's tableaus and controller
constants, Krylov.jl and NonlinearSolve.jl. The Rust implementation builds on faer.

## Quick start (Julia)

```julia
using EarthSciIntegrator

config = Dict(
    "esm_integrator" => "0.1.0",
    "model" => "toy:forced_decay",            # u' = -k u + sin(ωt)
    "schedule" => Dict("leaf" => "decay", "alg" => "RK4", "dt" => 0.1),
    "step" => Dict("dt" => 2),
    "adjoint" => Dict(
        "functional" => Dict("sum" => "u", "over" => "final"),
        "wrt" => ["u0", "params:numeric"],
    ),
)

run = build_run(config; tspan = (0.0, 2.0))   # validates; refuses with ConfigError
forward!(run)                                 # integrates and records the tape
J, ū0, p̄ = gradient(run)                      # discrete adjoint of the recorded steps
u, outputs, q = replay(run)                   # bit-for-bit replay on the tape
```

The same program in Rust is
[`docs/api/examples/rust/forward_and_gradient.rs`](docs/api/examples/rust/forward_and_gradient.rs). Both
programs run in CI.

## Repository layout

| Path | Contents |
|---|---|
| [`spec/`](spec/) | The normative specification: run config, planner and plan, methods and controllers, operator interface, tape, adjoint, toy problems, JSON Schemas, and method tableaus as data |
| [`julia/EarthSciIntegrator.jl`](julia/EarthSciIntegrator.jl) | The Julia package |
| [`rust/`](rust/) | The Rust crates: `earthsci-integrator` (core), `-planner`, `-solvers`, `-mpi` |
| [`python/`](python/) | The Python package, a runtime for one device on JAX (under construction) |
| [`tests/conformance/`](tests/conformance/) | The shared conformance suite: schema fixtures, planner fixtures and goldens, and the M1/M2 cases |
| [`docs/`](docs/) | [Architecture](docs/architecture.md), [past decisions and tradeoffs](docs/decisions.md) (frozen), the [requirements survey](docs/survey.md), and [RFCs](docs/rfcs/) for changes needed in sibling repositories |
| [`tools/`](tools/) | Scripts for goldens, tableau extraction and syncing package data |

## Building and testing

**Development dependency.** The Rust and Julia lane optimizations need an
unreleased EarthSciAST revision. Run the commands below from this checkout.
Julia 1.10 needs the helper because it ignores `[sources]`. Cargo workspace
patches and Julia project sources do not propagate to downstream packages.
Before publishing, replace both Git pins with a matching release that includes
EarthSciAST #1266 and #1277, then rerun planner conformance.

```sh
# Conformance tier 0: schemas and fixtures
pip install "jsonschema>=4.18" "earthsci-ast==0.23.0"
python tests/conformance/validate_schemas.py --require-esm

# Julia (1.10+)
julia --project=julia/EarthSciIntegrator.jl -e 'using Pkg; include("tools/julia-ast.jl"); Pkg.test()'

# Rust
cargo test --manifest-path rust/Cargo.toml --workspace

# Python (3.12+)
pip install -r python/requirements-plan.txt -e "./python[plan,test,dev]"
cargo build --manifest-path rust/Cargo.toml --locked -p earthsci-integrator-planner --example plan_one
export EARTHSCI_PLANNER=$PWD/rust/target/debug/examples/plan_one
export JAX_ENABLE_X64=1
(cd python && python -m pytest -q -n auto)
python -m earthsci_integrator.conformance run --suite m1 --out build/python-results
```

The Julia and Rust test suites and the Python conformance runner write conformance result files. CI then
compares the results of each two of them (conformance tier 3), using
[`tests/conformance/m1/compare_results.py`](tests/conformance/m1/compare_results.py).

The Julia tests write their results and plans to a new temporary directory for each run and remove it at the
end. Set `EARTHSCIINTEGRATOR_KEEP_RESULTS=1` to keep it and print its path, or `EARTHSCIINTEGRATOR_RESULTS` to
an absolute path to write there instead. A directory you name is used as it is: the tests reuse the plans they
find in it, so give each EarthSciAST version and each concurrent run its own.

The method tableaus live in `spec/tableaus/`. Each package keeps its own copy, because a released package
cannot reach `spec/`. After changing a tableau, run `tools/sync-package-data.sh` to refresh the copies.

## Dependencies on sibling packages

The specification targets [EarthSciAST](https://github.com/EarthSciML/EarthSciAST),
which loads and flattens models, and [EarthSciASTDiff](https://github.com/EarthSciML/EarthSciASTDiff),
which provides Jacobian band models and block factorization plans.

## License

[GNU Affero General Public License v3.0](LICENSE).
