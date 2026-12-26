---
title: "Other"
description: "Stable operations not yet placed in a topic."
type: "api"
---


| Operation | Kind | Bindings | Summary |
|---|---|---|---|
| [`build_plan_run`](/generated/api/ref/build_plan_run) | function | Julia | A run of the plan in `dir` (spec/operator-interface.md §8, spec/toy-problems.md §4): its operators built by `plan_problem`, its resolved schedule and step, over the plan's `time`. |
| [`load_plan`](/generated/api/ref/load_plan) | function | Rust | Reads the plan directory `dir` and builds every operator its schedule names (operator-interface.md §8). |
| [`load_plan_files`](/generated/api/ref/load_plan_files) | function | Rust | `load_plan` of a plan held in memory: its files by their paths relative to the plan directory, as `Planned::files` gives them. |
| [`load_plan_files_with`](/generated/api/ref/load_plan_files_with) | function | Rust | `load_plan_files` with the run-time options of `data`: its compiler and pass switches (D237, D249). |
| [`load_plan_files_with_array_inputs`](/generated/api/ref/load_plan_files_with_array_inputs) | function | Rust | `load_plan_files` with the documents reading the array parameters `names` from run-time slots, as `load_plan_with_array_inputs` (D218, D265). |
| [`load_plan_files_with_array_inputs_and_options`](/generated/api/ref/load_plan_files_with_array_inputs_and_options) | function | Rust | `load_plan_files_with_array_inputs` with the compiler and pass switches of `data`, as in `load_plan_files_with`. |
| [`load_plan_with`](/generated/api/ref/load_plan_with) | function | Rust | `load_plan`, fetching the data of a plan with `forcing` as `data` says (operator-interface.md §8.4). |
| [`observed_document`](/generated/api/ref/observed_document) | function | Julia, Rust | §6.8 (D132): the document that evaluates `observeds`, built as §6.5's frozen residual document: no terms, every state the zero right-hand side, and `FrozenEval.frozen_m` holding… |
| [`observed_names`](/generated/api/ref/observed_names) | function | Julia | The observeds `observed_values` reports, by flattened name in code-point order. |
| [`observed_values`](/generated/api/ref/observed_values) | function | Julia | Every observed of `O` at `(u, p, t)` with the forcing `F` (as `eval_slots` takes it), where `u` is the state in canonical order (empty for a document with no states) and `p` the… |
| [`pass_builds`](/generated/api/ref/pass_builds-function) | function | Julia, Rust | Every build of the plan so far, in the order built, as named tuples `(label, program, records)`: `label` the document's path in the plan (or what the build was for), `program`… |
| [`pass_summary`](/generated/api/ref/pass_summary-function) | function | Julia, Rust | What EarthSciAST's optimization passes did in the programs and Problems built for a plan, under the run's switches (D249). |
| [`pass_switches`](/generated/api/ref/pass_switches) | function | Julia, Rust | The switches `passes` (a dictionary or named tuple of `name => Bool`, a vector of pairs, or the text `"cadence_tiers=off,interning=off"`; `nothing`, none), checked before… |
| [`plan_in_memory`](/generated/api/ref/plan_in_memory) | function | Rust | `plan` of a run config and its model held in memory: needs no filesystem, so it serves wasm32. |
| [`plan_into`](/generated/api/ref/plan_into) | function | Julia, Rust | Plan the run config at `config_path` and write its plan directory `dir`, as `plan` then `write_plan` do, through the plan cache in the directory `cache` (spec/plan.md §11, D195;… |
| [`plan_problem`](/generated/api/ref/plan_problem) | function | Julia | Build every operator the resolved schedule of the plan in `dir` names, from its entry `operators.<name>` and its documents `derived/<name>.rhs.esm` and… |
| [`profile_enable`](/generated/api/ref/profile_enable) | function | Julia, Rust | Switch the run profile (spec/profile.md) on or off. |
| [`profile_enabled`](/generated/api/ref/profile_enabled) | function | Julia, Rust | Whether the run profile is on. |
| [`profile_format_table`](/generated/api/ref/profile_format_table) | function | Rust | The printed table of a report in the JSON form, whichever runtime wrote it. |
| [`profile_report`](/generated/api/ref/profile_report) | function | Julia, Rust | The run profile's report (spec/profile.md §2) of what was counted, in the form its JSON file takes; `profile_write_json` writes it and `profile_table` prints it. |
| [`profile_reset`](/generated/api/ref/profile_reset) | function | Julia, Rust | Forget everything the run profile counted so far. |
| [`profile_set_clock`](/generated/api/ref/profile_set_clock) | function | Rust | Gives the profile a clock, in seconds from any fixed origin: the host's on `wasm32`, which has none of its own. |
| [`profile_table`](/generated/api/ref/profile_table) | function | Julia, Rust | Print the run profile's report as the table of spec/profile.md §4, the same table the Rust runtime prints. |
| [`profile_write_json`](/generated/api/ref/profile_write_json) | function | Julia, Rust | Write the run profile's report as JSON to `path` (spec/profile.md §2). |
| [`read_run_config_bytes`](/generated/api/ref/read_run_config_bytes) | function | Rust | `read` of a run config's `bytes` already in hand, as if read from `path` (which places its `model` and names it in the plan's `inputs`). |
| [`solver_factorizations`](/generated/api/ref/solver_factorizations) | function | Rust | Iteration matrices a method step has factored on this thread. |
| [`threads_started`](/generated/api/ref/threads_started) | function | Rust | The number of threads this crate's runtime has started in this process, including `dt_scope` executors, grouped subcycles, pooled lanes and solves (spec/partitioning.md §4). |
| [`write_plan`](/generated/api/ref/write_plan) | function | Julia | Write the plan directory (spec/plan.md §1): `plan.json`, `derived/*.esm` and `plan.report.json`, and with `bandvalues = true` the conformance band-value files… |
| [`data_options`](/generated/api/ref/data_options) | type | Rust | The run-time options of the data layer (spec/operator-interface.md §8.4.2 item 1): in neither the run config nor the plan, since none changes what is computed. |
| [`diff_backend`](/generated/api/ref/diff_backend) | type | Julia | The planner's backend on EarthSciASTDiff (M2 stage 2), holding what one planning run derives: per operator its documents, bands and built evaluators, the initial state and the… |
| [`forcing_timeline`](/generated/api/ref/forcing_timeline) | type | Rust | The forcing epochs of a run (§8.4.3) and each epoch's buffers. |
| [`loaded_plan`](/generated/api/ref/loaded_plan) | type | Rust | A plan loaded for running: the problem its operators make and the run config of its resolved schedule and step. |
| [`observed_program`](/generated/api/ref/observed_program) | type | Julia, Rust | The document `doc` (a JSON object) built (`build_document`) from `observed_document``(doc)` for the DOF layout `L`, so that `observed_values` reads every observed of its… |
| [`pass_builds`](/generated/api/ref/pass_builds-type) | type | Rust | What the passes did in one build of a plan (`PassTally::builds`). |
| [`pass_summary`](/generated/api/ref/pass_summary-type) | type | Julia, Rust | The optimization passes over the programs and Problems built for one plan (D249): `switches` (the run's, as text), `builds` (each derived document's program once, each lane… |
| [`pass_tally`](/generated/api/ref/pass_tally) | type | Rust | What the passes did over the Problems and programs a loaded plan built: a handle that later builds (an initial state with other defaults, D218; a shifted product on first use)… |
| [`plan_cache_use`](/generated/api/ref/plan_cache_use) | type | Rust | What `crate::plan_into` did with the cache. |
| [`plan_server`](/generated/api/ref/plan_server) | type | Rust | A loaded plan, ready for runs with other values. |
| [`plan_validate`](/generated/api/ref/plan_validate) | type | Rust | Which of pass 8's checks the planner runs (spec/plan.md §8.1, D188). |
| [`planned_operator`](/generated/api/ref/planned_operator) | type | Julia, Rust | An operator a plan supplies (spec/operator-interface.md §8): the right-hand side and Jacobian documents built by EarthSciAST, the canonical DOFs it writes, its structure, and… |

[All topics](/generated/api)
