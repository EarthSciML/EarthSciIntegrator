# EarthSciIntegrator specification

**Spec version 0.1.0** (M0 draft, 2026-10-23), and **0.2.0**, which is 0.1.0 with recorded lifts (run-config.md §7.7, plan.md §7.8).

One spec, implemented natively in Julia ([`../julia/EarthSciIntegrator.jl`](../julia/EarthSciIntegrator.jl)) and Rust ([`../rust`](../rust)), checked against each other by a shared conformance suite ([`../tests/conformance`](../tests/conformance)) (D1, D8). A third runtime, in Python on JAX ([`../python`](../python)), is under construction (D292): it runs the fixed-step explicit conformance cases on the hand-written toy problems and names every construct it cannot run yet. The design and its reasons are in [`../docs/architecture.md`](../docs/architecture.md) and [`../docs/decisions.md`](../docs/decisions.md); this directory holds what implementations must do.

| Chapter | Contents | Status |
|---|---|---|
| [`run-config.md`](run-config.md) | The run configuration: operators, combinator semantics, macro-step control, axes, partition, precision, adjoint and output settings, and the rules the planner checks | M0 draft, M2 additions |
| [`plan.md`](plan.md) | The planner and its output: scope at M2, the passes, derived documents, resolved settings, validation, canonical form, conformance tier 1 | M2 draft |
| [`planner-errors.json`](planner-errors.json) | The planner's refusal codes, one per rule (D79) | M2 |
| [`adjoint.md`](adjoint.md) | The discrete adjoint: functional, tape, primitives, the adjoint step of every method family and combinator, accumulation, verification identities | M0 draft |
| [`methods.md`](methods.md) | Methods and controllers: the method catalogue, forward step forms, error estimates and norms, step-size control, first step, return codes | M1 draft |
| [`tableaus/`](tableaus/) | Method coefficients and controller constants as data, extracted from OrdinaryDiffEq (D54). The Julia package and the Rust solvers crate read copies in their own `data/` (a released package cannot reach `spec/`); refresh them with `tools/sync-package-data.sh` | M1 |
| [`operator-interface.md`](operator-interface.md) | What a leaf calls on an operator: right-hand side, derivative products, Jacobian storage, maps; operators a plan supplies | M1 draft, M2 §8 |
| [`partitioning.md`](partitioning.md) | Partitioning and executors in shared memory: `dt_scope`, lane pools, executors, ordered reductions, shards and re-sharding, forcing at scale, tiles for stencil leaves, invariance and its fixtures | M3 draft |
| [`device.md`](device.md) | Device steppers: the host contact rule, segment programs, fragments, times and loops, reductions and contraction, lanes, in-program recovery and the status word, the tape, output, restart and profile on a device, agreement, validation, and Rust's known deviations | draft (D296) |
| [`profile.md`](profile.md) | The run profile: counts and times by schedule node, document, solve, leaf and grouped subcycle, one format for both runtimes | draft (D247) |
| [`tape.md`](tape.md) | The tape, replay, checkpoints, and a serialized form for tests | M1 draft |
| [`toy-problems.md`](toy-problems.md) | The hand-written toy problems, the M1 conformance cases and checks, and result files; their `.esm` versions and the M2 end-to-end cases | M1 draft, M2 §4 |
| [`schemas/run-config.schema.json`](schemas/run-config.schema.json) | JSON Schema (2020-12) for run configs | 0.1.0 |
| [`schemas/plan.schema.json`](schemas/plan.schema.json) | JSON Schema (2020-12) for `plan.json` | 0.1.0, M2 |
| [`schemas/tableau.schema.json`](schemas/tableau.schema.json), [`schemas/cases.schema.json`](schemas/cases.schema.json), [`schemas/result.schema.json`](schemas/result.schema.json), [`schemas/planner-errors.schema.json`](schemas/planner-errors.schema.json) | Coefficient tables, conformance cases, result files, and the refusal-code list | 0.1.0 |

Chapters still to come: linear and nonlinear solvers beyond what methods.md states (batched block LU and leaf GMRES in §4, `solve` nodes in §15), events and callbacks (with the M1 implementations), and partitioning across ranks (M5; shared memory is [`partitioning.md`](partitioning.md)).

## Upstream versions

The implementations use these sibling dependencies. Conformance tier 0 pins the EarthSciAST Python binding to `earthsci-ast==0.23.0`. Both planners build with the same EarthSciAST revision and the same EarthSciASTDiff release: a patch release of either may change the derived documents (EarthSciAST 0.23.1 changed one, EarthSciASTDiff 0.9.3 did), and the planners MUST build a plan alike. Rust's versions are the ones in its lock file; Julia's `[compat]` and `[sources]` pin the same versions and EarthSciAST commit, and CI compares them.

| Package | Version | Used for |
|---|---|---|
| EarthSciAST (Julia, Rust, Python bindings) | Julia and Rust at [1f6db6d](https://github.com/EarthSciML/EarthSciAST/commit/1f6db6d7d063705f7e35f8032e303e3b82000edc) (esm 2.8.0), Python 0.23.0 (esm 2.7.0) | loading, flattening with per-term provenance (U2), the reaction lowering of esm-libraries-spec §4.6.2 and the lifted states' index sets, `solver.external` (U1), `solver.time_span` and `resolve_time_span` (U16), right-hand-side kernels, the public reentrant right-hand side `rhs_program` (U4), the optimization-pass switches and records (`passes`, `optimization_passes`, `PassRecord`; D249), the clock accessors `time_origin` and `timestamp_to_seconds`, Rust's `initial_state` |
| EarthSciASTDiff (Julia, Rust) | 0.9.7 | band models, structure-only band lists (`jacobian_bands(...; coefficients = false)`, Rust `jacobian_structure_view`), structure classes, the evaluation document with subtree sharing (the Jacobian document, spec/plan.md §6.2), the block factorization plan (`plan_factorization`, `serialize_plan`), Rust's `sysview_flat`, `stable_json` (spec/plan.md §0.2) |

## Conventions

- **MUST**, **MUST NOT** and **MAY** are normative. Paragraphs marked *informative*, *assumption* or *open question* are not.
- Decisions made before the decision log was frozen are cited as D*n* ([`../docs/decisions.md`](../docs/decisions.md)); newer ones are stated, with their reasons, in the section they govern and have no number. Architecture sections are cited as "architecture §*n*", and upstream asks as U*n* ([`../docs/rfcs/`](../docs/rfcs/)).
- A chapter's statements about the model refer to the flattened model EarthSciAST produces.

## Versioning

- The spec version is the run config's `esm_integrator` key. It is semver and independent of the esm format version (D24).
- Both schemas carry the version in their `$id`. A change that makes a previously valid run config invalid, or changes what a valid one means, is a major change once 1.0.0 is released; before that, a minor one.
- Each implementation exposes the version it implements (`EarthSciIntegrator.SPEC_VERSION`, `earthsci_integrator::SPEC_VERSION`) and refuses a run config for a version it does not implement.

## Conformance tiers

Architecture §12 defines tiers 1–4. M0 adds a tier 0 that runs today: [`../tests/conformance/validate_schemas.py`](../tests/conformance/validate_schemas.py) checks that the schemas are valid 2020-12 schemas, that every fixture under `*/valid/` validates and that every fixture under `*/invalid/` does not. From M2 it also checks the planner fixtures' structure and loads, validates and flattens every `.esm` fixture with EarthSciAST's Python binding, 0.9.0 (spec/plan.md §0.2, §9). Tier 1, the planner goldens, is spec/plan.md §9.
