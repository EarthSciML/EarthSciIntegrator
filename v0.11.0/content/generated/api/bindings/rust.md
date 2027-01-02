---
title: "Rust API index"
description: "Every stable name Rust exports, and its extension seams."
type: "api"
---


Documentation extracted with rustdoc JSON (rustdoc 1.101.0-nightly (21b707e3f 2026-09-30)), format_version 61.

Extension-tier names are on the [Rust extension page](/generated/api/extension/rust).

## Stable names

| Rust | Canonical | Kind | Summary |
|---|---|---|---|
| `adjoint::Gradient` | [`gradient_result`](/generated/api/ref/gradient_result) | type | The functional and its gradient. |
| `config::RunConfig` | [`run_config`](/generated/api/ref/run_config) | type | A run configuration. |
| `earthsci_integrator_planner::CacheUse` | [`plan_cache_use`](/generated/api/ref/plan_cache_use) | type | What `crate::plan_into` did with the cache. |
| `earthsci_integrator_planner::jcs::to_string` | [`jcs`](/generated/api/ref/jcs) | function | The canonical form of `v`. |
| `earthsci_integrator_planner::numeric::observed_document` | [`observed_document`](/generated/api/ref/observed_document) | function | The document `doc` with one new state per observed of its flattened model, so that a program built from it reports the observeds' values in its right-hand side: the observed at… |
| `earthsci_integrator_planner::numeric::Program` | [`observed_program`](/generated/api/ref/observed_program) | type | A document's right-hand side, compiled by EarthSciAST (`rhs_program`), with the permutation between its own state layout and the canonical order. |
| `earthsci_integrator_planner::Options` | [`plan_options`](/generated/api/ref/plan_options) | type | What the caller may give besides the run config. |
| `earthsci_integrator_planner::plan` | [`plan`](/generated/api/ref/plan) | function | Plans the run config at `path`. |
| `earthsci_integrator_planner::plan_in_memory` | [`plan_in_memory`](/generated/api/ref/plan_in_memory) | function | `plan` of a run config and its model held in memory: needs no filesystem, so it serves wasm32. |
| `earthsci_integrator_planner::plan_into` | [`plan_into`](/generated/api/ref/plan_into) | function | Plans the run config at `path` and writes its plan directory `out`, as `plan` with `astdiff::AstDiffBands` then `Planned::write` do. |
| `earthsci_integrator_planner::PlanError` | [`plan_error`](/generated/api/ref/plan_error) | error | Why planning stopped. |
| `earthsci_integrator_planner::Planned` | [`planned`](/generated/api/ref/planned) | type | Everything the planner computes for a run config. |
| `earthsci_integrator_planner::Refusal` | [`planner_refusal`](/generated/api/ref/planner_refusal) | error | A refusal: a code of spec/planner-errors.json, the JSON pointer into the run config it concerns (`/model` for the model), and a message. |
| `earthsci_integrator_planner::runconfig::from_bytes` | [`read_run_config_bytes`](/generated/api/ref/read_run_config_bytes) | function | `read` of a run config's `bytes` already in hand, as if read from `path` (which places its `model` and names it in the plan's `inputs`). |
| `earthsci_integrator_planner::runconfig::read` | [`read_run_config`](/generated/api/ref/read_run_config) | function | Step 1 of spec/plan.md §4: parse the run config, validate it against `schemas/run-config.schema.json` (`run_config_invalid`) and refuse a version this planner does not implement… |
| `earthsci_integrator_planner::runconfig::RunConfig` | [`planner_run_config`](/generated/api/ref/planner_run_config) | type | A run config as read from its file. |
| `earthsci_integrator_planner::Validate` | [`plan_validate`](/generated/api/ref/plan_validate) | type | Which of pass 8's checks the planner runs (spec/plan.md §8.1, D188). |
| `earthsci_integrator_solvers::controller::Controller` | [`controller`](/generated/api/ref/controller) | type | Controller constants plus the method's orders. |
| `earthsci_integrator_solvers::counters::factorizations` | [`solver_factorizations`](/generated/api/ref/solver_factorizations) | function | Iteration matrices a method step has factored on this thread. |
| `earthsci_integrator_solvers::erk::ErkError` | [`erk_error`](/generated/api/ref/erk_error) | error | The error estimate (spec/methods.md §3.2). |
| `earthsci_integrator_solvers::erk::ExplicitRk` | [`explicit_rk`](/generated/api/ref/explicit_rk) | type | An explicit Runge–Kutta method built from its table. |
| `earthsci_integrator_solvers::implicit::Implicit` | [`implicit`](/generated/api/ref/implicit) | type | An implicit method built from its table. |
| `earthsci_integrator_solvers::initdt::initial_dt` | [`initial_dt`](/generated/api/ref/initial_dt) | function | Computes the first step, its norms over the entries of the leaf's state vector `u0` that `tol` counts (all but its pure outputs, D213). |
| `earthsci_integrator_solvers::RhsFn` | [`rhs_fn`](/generated/api/ref/rhs_fn) | type | The leaf's right-hand side as methods see it: `f(out, u, t)` overwrites `out`. |
| `earthsci_integrator_solvers::rosenbrock::Rosenbrock` | [`rosenbrock`](/generated/api/ref/rosenbrock) | type | A Rosenbrock method built from its table. |
| `earthsci_integrator_solvers::Scalar` | [`scalar`](/generated/api/ref/scalar) | type | A floating-point element type for state vectors: `f32` or `f64`. |
| `earthsci_integrator_solvers::tableau::all_tableaus` | [`all_tableaus`](/generated/api/ref/all_tableaus) | function | Every table, by name. |
| `earthsci_integrator_solvers::tableau::Tableau` | [`tableau`](/generated/api/ref/tableau-type) | type | One coefficient table, as `spec/schemas/tableau.schema.json` defines it. |
| `earthsci_integrator_solvers::tableau::tableau` | [`tableau`](/generated/api/ref/tableau-function) | function | The table for run-config `alg` value `name`, if there is one. |
| `Error` | [`error`](/generated/api/ref/error) | error | Errors: refusals of a run config or schedule, and failed runs. |
| `forcing::DataOptions` | [`data_options`](/generated/api/ref/data_options) | type | The run-time options of the data layer (spec/operator-interface.md §8.4.2 item 1): in neither the run config nor the plan, since none changes what is computed. |
| `forcing::ForcingTimeline` | [`forcing_timeline`](/generated/api/ref/forcing_timeline) | type | The forcing epochs of a run (§8.4.3) and each epoch's buffers. |
| `operator::MapOperator` | [`map_operator`](/generated/api/ref/map_operator) | type | A map operator `u ← M(u, p, t, Δ)` (§7). |
| `operator::Operator` | [`operator`](/generated/api/ref/operator) | type | An additive term operator `f_k(u, p, t)` (§1, §3). |
| `passes::BuildPasses` | [`pass_builds`](/generated/api/ref/pass_builds-type) | type | What the passes did in one build of a plan (`PassTally::builds`). |
| `passes::parse_switches` | [`pass_switches`](/generated/api/ref/pass_switches) | function | The switches of the text `text` (EarthSciAST's form, `fuse=off,narrow=off`) for a run whose programs `compiler` builds, refused where they would not do what they say (D249): a… |
| `passes::PassSummary` | [`pass_summary`](/generated/api/ref/pass_summary-type) | type | The optimization passes over the programs and Problems built for one plan (D249). |
| `passes::PassTally` | [`pass_tally`](/generated/api/ref/pass_tally) | type | What the passes did over the Problems and programs a loaded plan built: a handle that later builds (an initial state with other defaults, D218; a shifted product on first use)… |
| `passes::PassTally::builds` | [`pass_builds`](/generated/api/ref/pass_builds-function) | function |  |
| `passes::PassTally::summary` | [`pass_summary`](/generated/api/ref/pass_summary-function) | function |  |
| `planned::load_plan` | [`load_plan`](/generated/api/ref/load_plan) | function | Reads the plan directory `dir` and builds every operator its schedule names (operator-interface.md §8). |
| `planned::load_plan_files` | [`load_plan_files`](/generated/api/ref/load_plan_files) | function | `load_plan` of a plan held in memory: its files by their paths relative to the plan directory, as `Planned::files` gives them. |
| `planned::load_plan_files_with` | [`load_plan_files_with`](/generated/api/ref/load_plan_files_with) | function | `load_plan_files` with the run-time options of `data`: its compiler and pass switches (D237, D249). |
| `planned::load_plan_files_with_array_inputs` | [`load_plan_files_with_array_inputs`](/generated/api/ref/load_plan_files_with_array_inputs) | function | `load_plan_files` with the documents reading the array parameters `names` from run-time slots, as `load_plan_with_array_inputs` (D218, D265). |
| `planned::load_plan_files_with_array_inputs_and_options` | [`load_plan_files_with_array_inputs_and_options`](/generated/api/ref/load_plan_files_with_array_inputs_and_options) | function | `load_plan_files_with_array_inputs` with the compiler and pass switches of `data`, as in `load_plan_files_with`. |
| `planned::load_plan_with` | [`load_plan_with`](/generated/api/ref/load_plan_with) | function | `load_plan`, fetching the data of a plan with `forcing` as `data` says (operator-interface.md §8.4). |
| `planned::LoadedPlan` | [`loaded_plan`](/generated/api/ref/loaded_plan) | type | A plan loaded for running: the problem its operators make and the run config of its resolved schedule and step. |
| `planned::PlannedOperator` | [`planned_operator`](/generated/api/ref/planned_operator) | type | An operator built from a plan (§8). |
| `profile::enabled` | [`profile_enabled`](/generated/api/ref/profile_enabled) | function | Whether the profile is on. |
| `profile::format_table` | [`profile_format_table`](/generated/api/ref/profile_format_table) | function | The printed table of a report in the JSON form, whichever runtime wrote it. |
| `profile::report` | [`profile_report`](/generated/api/ref/profile_report) | function | The report of what was counted (spec/profile.md §2), as JSON. |
| `profile::reset` | [`profile_reset`](/generated/api/ref/profile_reset) | function | Forgets everything counted so far. |
| `profile::set_clock` | [`profile_set_clock`](/generated/api/ref/profile_set_clock) | function | Gives the profile a clock, in seconds from any fixed origin: the host's on `wasm32`, which has none of its own. |
| `profile::set_enabled` | [`profile_enable`](/generated/api/ref/profile_enable) | function | Switches the profile on or off. |
| `profile::table_text` | [`profile_table`](/generated/api/ref/profile_table) | function | The report as the printed table (spec/profile.md §4). |
| `profile::write_json` | [`profile_write_json`](/generated/api/ref/profile_write_json) | function | Writes the report as JSON to `path`. |
| `schedule::ForwardRun` | [`forward_run`](/generated/api/ref/forward_run) | type | The result of a forward run or a replay. |
| `schedule::RunSpec` | [`run_spec`](/generated/api/ref/run_spec) | type | A configured run: problem, schedule, interval, macro step, outputs and the adjoint settings. |
| `serve::Server` | [`plan_server`](/generated/api/ref/plan_server) | type | A loaded plan, ready for runs with other values. |
| `SPEC_VERSION` | [`spec_version`](/generated/api/ref/spec_version) | constant | Version of the integrator spec (the run config's `esm_integrator` key) this crate implements. |
| `tape::Tape` | [`tape`](/generated/api/ref/tape) | type | The tape of a run. |
| `threads_started` | [`threads_started`](/generated/api/ref/threads_started) | function | The number of threads this crate's runtime has started in this process, including `dt_scope` executors, grouped subcycles, pooled lanes and solves (spec/partitioning.md §4). |
| `toy::toy_problem` | [`toy_problem`](/generated/api/ref/toy_problem-function) | function | Builds the toy problem a case's `model: "toy:<problem>[/<variant>]"` names. |
| `toy::ToyProblem` | [`toy_problem`](/generated/api/ref/toy_problem-type) | type | A toy problem: its operators, layout, parameters, initial state, interval and the facts the conformance checks use. |
