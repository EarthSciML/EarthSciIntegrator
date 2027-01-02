---
title: "Julia API index"
description: "Every stable name Julia exports, and its extension seams."
type: "api"
---


**Package:** `EarthSciIntegrator` 0.11.0

Documentation extracted with Base.Docs (Julia 1.13.6).

Extension-tier names are on the [Julia extension page](/generated/api/extension/julia).

## Stable names

| Julia | Canonical | Kind | Summary |
|---|---|---|---|
| `apply!` | [`apply`](/generated/api/ref/apply) | function | Apply the map operator: `out = M(u, p, t, Δ)`, recording in `mask` (one byte per decision) the discrete decisions taken; the adjoint holds them fixed (operator-interface.md §7). |
| `BandEntry` | [`band_entry`](/generated/api/ref/band_entry) | type | One entry of EarthSciASTDiff's band list (esm-jacobian-spec §4), in the form its `serialize_band` writes, without `coef`: |
| `build_plan_run` | [`build_plan_run`](/generated/api/ref/build_plan_run) | function | A run of the plan in `dir` (spec/operator-interface.md §8, spec/toy-problems.md §4): its operators built by `plan_problem`, its resolved schedule and step, over the plan's `time`. |
| `build_run` | [`build_run`](/generated/api/ref/build_run) | function | Build a run from a run config (a parsed JSON object). |
| `ConfigError` | [`config_error`](/generated/api/ref/config_error) | error | Raised when a run config is invalid for a reason the schema cannot check (spec/run-config.md §8). |
| `DiffBackend` | [`diff_backend`](/generated/api/ref/diff_backend) | type | The planner's backend on EarthSciASTDiff (M2 stage 2), holding what one planning run derives: per operator its documents, bands and built evaluators, the initial state and the… |
| `forward!` | [`forward`](/generated/api/ref/forward) | function | Run the schedule forward over the case's interval with every leaf's controller on, recording the outputs and step counts. |
| `ft!` | [`ft`](/generated/api/ref/ft) | function | `out += ∂f_k/∂t`: the explicit time derivative. |
| `ft_vjp_p!` | [`ft_vjp_p`](/generated/api/ref/ft_vjp_p) | function | `out += ∇_p (νᵀ ∂f_k/∂t)`. |
| `ft_vjp_u!` | [`ft_vjp_u`](/generated/api/ref/ft_vjp_u) | function | `out += ∇_u (νᵀ ∂f_k/∂t)`. |
| `gradient` | [`gradient`](/generated/api/ref/gradient) | function | The discrete adjoint gradient of the run's functional on the frozen tape (spec/adjoint.md §2.2): `ū₀ = λ(t₀)` (§6.2) and `p̄` over every parameter, with NaN for every parameter… |
| `hess_p!` | [`hess_p`](/generated/api/ref/hess_p) | function | `out += ∇_p Σᵢ μᵢᵀ J_k(u) wᵢ`, for `μ` a vector of `(μᵢ, wᵢ)` pairs. |
| `hess_u!` | [`hess_u`](/generated/api/ref/hess_u) | function | `out += ∇_u Σᵢ μᵢᵀ J_k(u) wᵢ`, for `μ` a vector of `(μᵢ, wᵢ)` pairs. |
| `jac!` | [`jac`](/generated/api/ref/jac) | function | `J_k(u)` accumulated into the leaf's matrix storage (operator-interface.md §4). |
| `jcs` | [`jcs`](/generated/api/ref/jcs) | function | `x` (dictionaries, vectors, strings, numbers, booleans, `nothing`) serialized as RFC 8785 canonical JSON (spec/plan.md §2.1). |
| `jvp_u!` | [`jvp_u`](/generated/api/ref/jvp_u) | function | `out += J_k(u) v`: the Jacobian-vector product. |
| `map_jvp!` | [`map_jvp`](/generated/api/ref/map_jvp) | function | The Jacobian-vector product `(∂M/∂u) v_u + (∂M/∂p) v_p` of a map operator, with the decisions in `mask` held fixed, written to `out`, for tangent checks (operator-interface.md §7). |
| `map_vjp!` | [`map_vjp`](/generated/api/ref/map_vjp) | function | Accumulate the vector-Jacobian product of a map operator, with the decisions in `mask` held fixed, into `out_u` and `out_p` (operator-interface.md §7). |
| `observed_document` | [`observed_document`](/generated/api/ref/observed_document) | function | §6.8 (D132): the document that evaluates `observeds`, built as §6.5's frozen residual document: no terms, every state the zero right-hand side, and `FrozenEval.frozen_m` holding… |
| `observed_names` | [`observed_names`](/generated/api/ref/observed_names) | function | The observeds `observed_values` reports, by flattened name in code-point order. |
| `observed_values` | [`observed_values`](/generated/api/ref/observed_values) | function | Every observed of `O` at `(u, p, t)` with the forcing `F` (as `eval_slots` takes it), where `u` is the state in canonical order (empty for a document with no states) and `p` the… |
| `ObservedDocument` | [`observed_program`](/generated/api/ref/observed_program) | type | The document `doc` (a JSON object) built (`build_document`) from `observed_document``(doc)` for the DOF layout `L`, so that `observed_values` reads every observed of its… |
| `odefunction` | [`odefunction`](/generated/api/ref/odefunction) | function | The sum of a leaf's operators as a `SciMLBase.ODEFunction`. |
| `pass_builds` | [`pass_builds`](/generated/api/ref/pass_builds-function) | function | Every build of the plan so far, in the order built, as named tuples `(label, program, records)`: `label` the document's path in the plan (or what the build was for), `program`… |
| `pass_summary` | [`pass_summary`](/generated/api/ref/pass_summary-function) | function | What EarthSciAST's optimization passes did in the programs and Problems built for a plan, under the run's switches (D249). |
| `pass_switches` | [`pass_switches`](/generated/api/ref/pass_switches) | function | The switches `passes` (a dictionary or named tuple of `name => Bool`, a vector of pairs, or the text `"cadence_tiers=off,interning=off"`; `nothing`, none), checked before… |
| `PassSummary` | [`pass_summary`](/generated/api/ref/pass_summary-type) | type | The optimization passes over the programs and Problems built for one plan (D249): `switches` (the run's, as text), `builds` (each derived document's program once, each lane… |
| `PendingBackend` | [`pending_backend`](/generated/api/ref/pending_backend) | type | A backend without EarthSciASTDiff, for tests of the passes that need none of it (M2 stage 1's): nothing is derived. |
| `plan` | [`plan`](/generated/api/ref/plan) | function | Plan the run config at `config_path` (spec/plan.md): read and flatten its model, run passes 1–4, check and resolve the schedule and the settings, and resolve strategies, then… |
| `plan_dict` | [`plan_dict`](/generated/api/ref/plan_dict) | function | The whole `plan.json` object (spec/plan.md §3) of a `plan` draft. |
| `plan_into` | [`plan_into`](/generated/api/ref/plan_into) | function | Plan the run config at `config_path` and write its plan directory `dir`, as `plan` then `write_plan` do, through the plan cache in the directory `cache` (spec/plan.md §11, D195;… |
| `plan_json` | [`plan_json`](/generated/api/ref/plan_json) | function | `plan.json`'s bytes: `plan_dict` as RFC 8785 canonical JSON (§2.1). |
| `plan_problem` | [`plan_problem`](/generated/api/ref/plan_problem) | function | Build every operator the resolved schedule of the plan in `dir` names, from its entry `operators.<name>` and its documents `derived/<name>.rhs.esm` and… |
| `PlanBackend` | [`plan_backend`](/generated/api/ref/plan_backend) | type | What the planner needs from EarthSciASTDiff: a term's bands (§5.2.2), an operator's structure (§5.4), the Gershgorin bound (§5.5.2), and the derived documents with their… |
| `PlannedOperator` | [`planned_operator`](/generated/api/ref/planned_operator) | type | An operator a plan supplies (spec/operator-interface.md §8): the right-hand side and Jacobian documents built by EarthSciAST, the canonical DOFs it writes, its structure, and… |
| `PlannerRefusal` | [`planner_refusal`](/generated/api/ref/planner_refusal) | error | The planner refuses its inputs: `code` is one of spec/planner-errors.json's codes, `at` the JSON pointer into the run config of the offending key (`/model` for a refusal about… |
| `PlannerStageError` | [`planner_stage_error`](/generated/api/ref/planner_stage_error) | error | A part of the plan that needs EarthSciASTDiff (term and operator bands, structure, the Gershgorin bound, derived documents and validation), asked of a `PlanBackend` that cannot… |
| `profile_enable!` | [`profile_enable`](/generated/api/ref/profile_enable) | function | Switch the run profile (spec/profile.md) on or off. |
| `profile_enabled` | [`profile_enabled`](/generated/api/ref/profile_enabled) | function | Whether the run profile is on. |
| `profile_report` | [`profile_report`](/generated/api/ref/profile_report) | function | The run profile's report (spec/profile.md §2) of what was counted, in the form its JSON file takes; `profile_write_json` writes it and `profile_table` prints it. |
| `profile_reset!` | [`profile_reset`](/generated/api/ref/profile_reset) | function | Forget everything the run profile counted so far. |
| `profile_table` | [`profile_table`](/generated/api/ref/profile_table) | function | Print the run profile's report as the table of spec/profile.md §4, the same table the Rust runtime prints. |
| `profile_write_json` | [`profile_write_json`](/generated/api/ref/profile_write_json) | function | Write the run profile's report as JSON to `path` (spec/profile.md §2). |
| `replay` | [`replay`](/generated/api/ref/replay) | function | Replay the whole run on the frozen tape (spec/adjoint.md §2.2), generic over the element types of `u0` and `p`. |
| `ReplayMismatchError` | [`replay_mismatch_error`](/generated/api/ref/replay_mismatch_error) | error | Raised when a tape does not fit the run it is replayed for (spec/tape.md §3): a record missing or of the wrong kind, an interval other than the one the schedule gives the… |
| `rhs!` | [`rhs`](/generated/api/ref/rhs) | function | `out += f_k(u, p, t)`: the operator's contribution to the right-hand side. |
| `Sensitivities` | [`sensitivities_result`](/generated/api/ref/sensitivities_result) | type | What `sensitivities` returns: `names`, one per tangent; `times`, the run's start and output times; `states`, at each of those times the tangents of the model state, a column per… |
| `sensitivities` | [`sensitivities`](/generated/api/ref/sensitivities) | function | The derivatives of the run's states and functional with respect to a few inputs. |
| `SPEC_VERSION` | [`spec_version`](/generated/api/ref/spec_version) | constant | Version of the integrator spec (the run config's `esm_integrator` key) this package implements. |
| `TABLEAUS` | [`tableaus`](/generated/api/ref/tableaus) | constant | Every method's `Tableau`, keyed by run-config `alg` name, read from `data/tableaus/*.json` (a copy of `spec/tableaus`) at precompile time. |
| `toy_problem` | [`toy_problem`](/generated/api/ref/toy_problem-function) | function | The toy problem a conformance case's `model` names: `toy:<problem>` or `toy:<problem>/<variant>` (toy-problems.md §2). |
| `UnsupportedError` | [`unsupported_error`](/generated/api/ref/unsupported_error) | error | Raised when a run config asks for something this implementation does not support yet (spec/run-config.md §8 rule 16): a method family not implemented in this stage, a combinator… |
| `vjp_p!` | [`vjp_p`](/generated/api/ref/vjp_p) | function | `out += f_{k,p}(u)ᵀ w`: the vector-Jacobian product with respect to the parameters. |
| `vjp_u!` | [`vjp_u`](/generated/api/ref/vjp_u) | function | `out += J_k(u)ᵀ w`: the vector-Jacobian product with respect to the state. |
| `write_plan` | [`write_plan`](/generated/api/ref/write_plan) | function | Write the plan directory (spec/plan.md §1): `plan.json`, `derived/*.esm` and `plan.report.json`, and with `bandvalues = true` the conformance band-value files… |
