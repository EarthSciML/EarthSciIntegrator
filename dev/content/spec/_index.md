---
title: "EarthSciIntegrator specification"
weight: 5
---

**Spec version 0.1.0** (M0 draft, 2026-10-23), and **0.2.0**, which is 0.1.0 with recorded lifts (run-config.md §7.7, plan.md §7.8).

One spec, implemented natively in Julia ([`../julia/EarthSciIntegrator.jl`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/julia/EarthSciIntegrator.jl)) and Rust ([`../rust`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/rust)), checked against each other by a shared conformance suite ([`../tests/conformance`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/tests/conformance)) (D1, D8). A third runtime, in Python on JAX ([`../python`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/python)), is under construction (D292): it runs the fixed-step explicit conformance cases on the hand-written toy problems and names every construct it cannot run yet. The design and its reasons are in [`../docs/architecture.md`](/architecture/) and [`../docs/decisions.md`](/decisions/); this directory holds what implementations must do.

| Chapter | Contents | Status |
|---|---|---|
| [`run-config.md`](/spec/run-config/) | The run configuration: operators, combinator semantics, macro-step control, axes, partition, precision, adjoint and output settings, and the rules the planner checks | M0 draft, M2 additions |
| [`plan.md`](/spec/plan/) | The planner and its output: scope at M2, the passes, derived documents, resolved settings, validation, canonical form, conformance tier 1 | M2 draft |
| [`planner-errors.json`](/files/spec/planner-errors.json) | The planner's refusal codes, one per rule (D79) | M2 |
| [`adjoint.md`](/spec/adjoint/) | The discrete adjoint: functional, tape, primitives, the adjoint step of every method family and combinator, accumulation, verification identities | M0 draft |
| [`methods.md`](/spec/methods/) | Methods and controllers: the method catalogue, forward step forms, error estimates and norms, step-size control, first step, return codes | M1 draft |
| [`tableaus/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/spec/tableaus) | Method coefficients and controller constants as data, extracted from OrdinaryDiffEq (D54). The Julia package and the Rust solvers crate read copies in their own `data/` (a released package cannot reach `spec/`); refresh them with `tools/sync-package-data.sh` | M1 |
| [`operator-interface.md`](/spec/operator-interface/) | What a leaf calls on an operator: right-hand side, derivative products, Jacobian storage, maps; operators a plan supplies | M1 draft, M2 §8 |
| [`partitioning.md`](/spec/partitioning/) | Partitioning and executors in shared memory: `dt_scope`, lane pools, executors, ordered reductions, shards and re-sharding, forcing at scale, tiles for stencil leaves, invariance and its fixtures | M3 draft |
| [`device.md`](/spec/device/) | Device steppers: the host contact rule, segment programs, fragments, times and loops, reductions and contraction, lanes, in-program recovery and the status word, the tape, output, restart and profile on a device, agreement, validation, and Rust's known deviations | draft (D296) |
| [`profile.md`](/spec/profile/) | The run profile: counts and times by schedule node, document, solve, leaf and grouped subcycle, one format for both runtimes | draft (D247) |
| [`tape.md`](/spec/tape/) | The tape, replay, checkpoints, and a serialized form for tests | M1 draft |
| [`toy-problems.md`](/spec/toy-problems/) | The hand-written toy problems, the M1 conformance cases and checks, and result files; their `.esm` versions and the M2 end-to-end cases | M1 draft, M2 §4 |
| [`schemas/run-config.schema.json`](/files/spec/schemas/run-config.schema.json) | JSON Schema (2020-12) for run configs | 0.1.0 |
| [`schemas/plan.schema.json`](/files/spec/schemas/plan.schema.json) | JSON Schema (2020-12) for `plan.json` | 0.1.0, M2 |
| [`schemas/tableau.schema.json`](/files/spec/schemas/tableau.schema.json), [`schemas/cases.schema.json`](/files/spec/schemas/cases.schema.json), [`schemas/result.schema.json`](/files/spec/schemas/result.schema.json), [`schemas/planner-errors.schema.json`](/files/spec/schemas/planner-errors.schema.json) | Coefficient tables, conformance cases, result files, and the refusal-code list | 0.1.0 |

Chapters still to come: linear and nonlinear solvers beyond what methods.md states (batched block LU and leaf GMRES in §4, `solve` nodes in §15), events and callbacks (with the M1 implementations), and partitioning across ranks (M5; shared memory is [`partitioning.md`](/spec/partitioning/)).

## Upstream versions

The implementations use these sibling dependencies. Conformance tier 0 pins the EarthSciAST Python binding to `earthsci-ast==0.23.0`. Both planners build with the same EarthSciAST revision and the same EarthSciASTDiff release: a patch release of either may change the derived documents (EarthSciAST 0.23.1 changed one, EarthSciASTDiff 0.9.3 did), and the planners MUST build a plan alike. Rust's versions are the ones in its lock file; Julia's `[compat]` and `[sources]` pin the same versions and EarthSciAST commit, and CI compares them.

| Package | Version | Used for |
|---|---|---|
| EarthSciAST (Julia, Rust, Python bindings) | Julia and Rust at [d7ac8f1](https://github.com/EarthSciML/EarthSciAST/commit/d7ac8f10bb92f4b6b228ce9081eead64deee36c9) (esm 2.8.0), Python 0.23.0 (esm 2.7.0) | loading, flattening with per-term provenance (U2), the reaction lowering of esm-libraries-spec §4.6.2 and the lifted states' index sets, `solver.external` (U1), `solver.time_span` and `resolve_time_span` (U16), right-hand-side kernels, the public reentrant right-hand side `rhs_program` (U4), the optimization-pass switches and records (`passes`, `optimization_passes`, `PassRecord`; D249), the clock accessors `time_origin` and `timestamp_to_seconds`, Rust's `initial_state` |
| EarthSciASTDiff (Julia, Rust) | 0.9.7 | band models, structure-only band lists (`jacobian_bands(...; coefficients = false)`, Rust `jacobian_structure_view`), structure classes, the evaluation document with subtree sharing (the Jacobian document, spec/plan.md §6.2), the block factorization plan (`plan_factorization`, `serialize_plan`), Rust's `sysview_flat`, `stable_json` (spec/plan.md §0.2) |

## Conventions

- **MUST**, **MUST NOT** and **MAY** are normative. Paragraphs marked *informative*, *assumption* or *open question* are not.
- Decisions made before the decision log was frozen are cited as D*n* ([`../docs/decisions.md`](/decisions/)); newer ones are stated, with their reasons, in the section they govern and have no number. Architecture sections are cited as "architecture §*n*", and upstream asks as U*n* ([`../docs/rfcs/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/docs/rfcs)).
- A chapter's statements about the model refer to the flattened model EarthSciAST produces.

## Versioning

- The spec version is the run config's `esm_integrator` key. It is semver and independent of the esm format version (D24).
- Both schemas carry the version in their `$id`. A change that makes a previously valid run config invalid, or changes what a valid one means, is a major change once 1.0.0 is released; before that, a minor one.
- Each implementation exposes the version it implements (`EarthSciIntegrator.SPEC_VERSION`, `earthsci_integrator::SPEC_VERSION`) and refuses a run config for a version it does not implement.

## Conformance tiers

Architecture §12 defines tiers 1–4. M0 adds a tier 0 that runs today: [`../tests/conformance/validate_schemas.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/validate_schemas.py) checks that the schemas are valid 2020-12 schemas, that every fixture under `*/valid/` validates and that every fixture under `*/invalid/` does not. From M2 it also checks the planner fixtures' structure and loads, validates and flattens every `.esm` fixture with EarthSciAST's Python binding, 0.9.0 (spec/plan.md §0.2, §9). Tier 1, the planner goldens, is spec/plan.md §9.
