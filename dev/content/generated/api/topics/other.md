---
title: "Other"
description: "Stable operations not yet placed in a topic."
type: "api"
---


| Operation | Kind | Bindings | Summary |
|---|---|---|---|
| [`build_plan_run`](/generated/api/ref/build_plan_run) | function | Julia | A run of the plan in `dir` (spec/operator-interface.md §8, spec/toy-problems.md §4): its operators built by `plan_problem`, its resolved schedule and step, over the plan's `time`. |
| [`load_plan`](/generated/api/ref/load_plan) | function | Rust |  |
| [`load_plan_files`](/generated/api/ref/load_plan_files) | function | Rust |  |
| [`load_plan_with`](/generated/api/ref/load_plan_with) | function | Rust |  |
| [`observed_document`](/generated/api/ref/observed_document) | function | Julia, Rust | §6.8 (D132): the document that evaluates `observeds`, built as §6.5's frozen residual document: no terms, every state the zero right-hand side, and `FrozenEval.frozen_m` holding… |
| [`observed_names`](/generated/api/ref/observed_names) | function | Julia | The observeds `observed_values` reports, by flattened name in code-point order. |
| [`observed_values`](/generated/api/ref/observed_values) | function | Julia | Every observed of `O` at `(u, p, t)` with the forcing `F` (as `eval_slots` takes it), where `u` is the state in canonical order (empty for a document with no states) and `p` the… |
| [`plan_in_memory`](/generated/api/ref/plan_in_memory) | function | Rust |  |
| [`plan_into`](/generated/api/ref/plan_into) | function | Julia, Rust | Plan the run config at `config_path` and write its plan directory `dir`, as `plan` then `write_plan` do, through the plan cache in the directory `cache` (spec/plan.md §11, D195;… |
| [`plan_problem`](/generated/api/ref/plan_problem) | function | Julia | Build every operator the resolved schedule of the plan in `dir` names, from its entry `operators.<name>` and its documents `derived/<name>.rhs.esm` and… |
| [`read_run_config_bytes`](/generated/api/ref/read_run_config_bytes) | function | Rust |  |
| [`write_plan`](/generated/api/ref/write_plan) | function | Julia | Write the plan directory (spec/plan.md §1): `plan.json`, `derived/*.esm` and `plan.report.json`, and with `bandvalues = true` the conformance band-value files… |
| [`data_options`](/generated/api/ref/data_options) | type | Rust |  |
| [`diff_backend`](/generated/api/ref/diff_backend) | type | Julia | The planner's backend on EarthSciASTDiff (M2 stage 2), holding what one planning run derives: per operator its documents, bands and built evaluators, the initial state and the… |
| [`forcing_timeline`](/generated/api/ref/forcing_timeline) | type | Rust |  |
| [`loaded_plan`](/generated/api/ref/loaded_plan) | type | Rust |  |
| [`observed_program`](/generated/api/ref/observed_program) | type | Julia, Rust | The document `doc` (a JSON object) built (`build_document`) from `observed_document``(doc)` for the DOF layout `L`, so that `observed_values` reads every observed of its… |
| [`plan_cache_use`](/generated/api/ref/plan_cache_use) | type | Rust |  |
| [`plan_validate`](/generated/api/ref/plan_validate) | type | Rust |  |
| [`planned_operator`](/generated/api/ref/planned_operator) | type | Julia, Rust | An operator a plan supplies (spec/operator-interface.md §8): the right-hand side and Jacobian documents built by EarthSciAST, the canonical DOFs it writes, its structure, and… |

[All topics](/generated/api)
