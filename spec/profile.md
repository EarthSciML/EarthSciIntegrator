# The run profile

**Status:** draft (D247). Both runtimes implement it, except the `segments` section (§3.6, D302), which no runtime writes yet.

A run profile counts and times the work of runs: each schedule node's invocations and wall time, each derived document's evaluations, and the passes, Jacobians, factorizations, steps, rejections, trials and lock-step rounds of the solves, leaves and grouped subcycles. Both runtimes write it in one format with the same names for the same things, so the reports of one plan from the two runtimes can be compared line by line. Profiling changes nothing a run computes.

## 1. Switching it on

| | Rust (`earthsci_integrator::profile`) | Julia (`EarthSciIntegrator`) |
|---|---|---|
| On or off | `set_enabled(bool)`; outside WebAssembly also the environment variable `ESI_PROFILE` (any value), read once | `profile_enable!(on = true)` |
| Forget what was counted | `reset()` | `profile_reset!()` |
| The report (§2) | `report()`, a `serde_json::Value` | `profile_report()`, an `OrderedDict` |
| The table (§4) | `table_text()`; `format_table(&report)` for any report | `profile_table(io = stderr)` |
| Write the JSON file | `write_json(path)` | `profile_write_json(path)` |
| A clock | `set_clock(fn() -> f64)`, for `wasm32` hosts | `time_ns` |

The profile counts the work of the forward runs made while it is on, over every run of the process, until it is reset. Work outside a forward run, such as loading a plan, computing its initial state, replay or computing an adjoint gradient, is not counted. Julia's allocation total samples the process allocator during each run, so it can include allocations from concurrent tasks. It is off by default. While it is off, a hook costs one load of a flag and the runtimes allocate nothing for it.

Rust's command-line tool `run_plan` (and any program linking the Rust runtime outside WebAssembly) prints the table to standard error when the process exits if `ESI_PROFILE` is set, and with `ESI_PROFILE_JSON=<file>` also writes the report there. Julia's `tools/run_plan.jl` does the same with the same two variables.

On `wasm32-unknown-unknown` there is no clock and no environment. The profile is switched on with `set_enabled`, and the report holds the counts; its times are `null`, and `clock` is `false`, unless the host gave a clock with `set_clock`.

## 2. The report

The report is one JSON object:

| Key | Value |
|---|---|
| `format` | `"earthsci-integrator profile"` |
| `version` | `1` |
| `runtime` | `"rust"` or `"julia"` |
| `clock` | whether the times were measured |
| `run` | `runs`, the forward runs; `macro_steps`, the macro steps they took; `seconds`, their wall time; `allocated_bytes`, the memory the runs allocated where the language reports it cheaply (Julia), else `null` |
| `nodes` | one row per schedule node (§3.1) |
| `leaves` | one row per `leaf` node (§3.2) |
| `solves` | one row per `solve` node and per leaf with a consistent initialization (§3.3) |
| `subcycles` | one row per `subcycle` with `group` or `tolerance` that ran (§3.4) |
| `documents` | one row per derived document and place of evaluation that was evaluated (§3.5) |
| `segments` | from a device stepper only (spec/device.md): one row per device program call (§3.6); absent otherwise |

Times are seconds of wall time (`null` without a clock, and for the nodes and documents inside a device program). Every count is a non-negative integer.

`run.group_samples`, in the Rust runtime when a subcycle's group sampled any, counts the samples taken inside groups (spec/methods.md §18.5): `held_inputs` and `switching_values`, each with `group`, those evaluated at the group's cells, and `domain`, those evaluated over the whole domain, including when the producer has no evaluation at cells.

When Rust runs the lowered `xla_step` backend, `run.xla_step_runs` counts those runs. Their run time and macro steps are included in the totals. The lowered backend provides no node, document, solve, leaf or subcycle rows.

## 3. What is counted

Names come from the plan: a node's path is made of the schedule's node ids, and a document's name is its file name in the plan directory. The runtimes hold no list of names.

### 3.1 Schedule nodes

A node's **path** is the ids of its ancestors and its own, from the root, joined by `/`, for example `root/astem_call/astem_substeps/mesa_phase`. A grouped subcycle's groups share one child (its ids are the same in every group), which is listed once under the subcycle. The rows are in the schedule's order, parents before children, and list every node of the schedule, invoked or not. Node, leaf, solve and subcycle rows carry a `layout` field. Together, `layout` and `path` identify a row within its section. Layouts with the same ordered paths and kinds share counters. Documents and run totals aggregate across layouts.

The layout field is the lowercase SHA-256 hex digest of the preorder paths and kinds. Encode each path and kind as its decimal UTF-8 byte length followed by `:` and the field's UTF-8 bytes, then concatenate the fields. Use `grouped_subcycle` for the kind of a subcycle with grouping or tolerance when computing the digest.

| Field | Meaning |
|---|---|
| `kind` | `leaf`, `map`, `solve`, `sequence`, `strang`, `subcycle`, `every` or `split_explicit` |
| `invocations` | the node's invocations, over all groups and trials |
| `seconds` | their wall time, the node's children included |
| `self_seconds` | `seconds` less its children's `seconds` (a child that was not invoked counting its own children's); `0` for a node not invoked |

The root is timed as a node also when `step.after` runs its children without invoking it. A grouped subcycle whose child is a sequence runs the sequence's children itself, so the sequence shows no invocations. *Informative:* the leaves of a grouped subcycle run as lanes of lock-step batches (D232) run together, so they have no time of their own: their invocations, steps, Jacobians and factorizations are counted (§3.2), and their time is the subcycle's. When groups run on several threads (D208, D231), the times of the nodes under the subcycle add up over the threads and can exceed the subcycle's.

### 3.2 Leaves

| Field | Meaning |
|---|---|
| `steps`, `rejected` | accepted and rejected steps, as each invocation's tape record counts them |
| `singular` | of the rejected steps, those whose iteration matrix was singular (spec/methods.md §4.2) |
| `jacobians` | Jacobians of the leaf's operators formed; a Rosenbrock attempt after a rejected one takes that one's (spec/methods.md §4.2) and forms none |
| `jacobian_reuses` | Jacobians taken from one kept over a grouped trial's start point instead of formed (D219) |
| `factorizations` | iteration matrices factored (a Rosenbrock attempt's $W$, an implicit stage's Newton matrix) |

### 3.3 Solves

The counts of a `solve` node's solves, and of a leaf's consistent initialization (spec/methods.md §14.4) under the leaf's path:

| Field | Meaning |
|---|---|
| `attempts` | attempts, the first and each `recover` attempt (§15.7) |
| `iterations` | passes of a `relax` method, iterations of the others, over all attempts |
| `blocks_iterated` | for `relax`, and for a method that converges per block (spec/methods.md §15.2, D256), the blocks still taking passes or iterating, summed over the passes or iterations (so `blocks_iterated / iterations` is the mean number of blocks a pass iterates); `0` for the others |
| `jacobians` | Jacobians formed (a chord iteration's kept one is not formed again); `0` for a leaf's initialization |
| `factorizations` | the linear solves' block matrices factored, a retry with the fallback shift (D235) counted again; `0` for a leaf's initialization |
| `start_evaluations` | evaluations of the frozen documents for the bounds and scales (D125) and the attempt's start values |
| `observed_evaluations` | evaluations of the frozen documents for the reported `last_pass` observeds (D221) |
| `kernel_solves` | in the Rust runtime, when there are some: the `relax` solves whose passes were made together with those of other groups (spec/partitioning.md §3.1, D318) |

`start_evaluations` and `observed_evaluations` count the evaluations made: values an invocation takes from its last evaluation, or `last_pass` observeds taken from the passes (spec/methods.md §15.10, D245), are not counted. The document evaluations within a `relax` pass count in §3.5. When the combined-evaluation conditions of [spec/methods.md §15.10](methods.md#1510-evaluations-within-an-invocation-d245) hold, including f64 precision, step 1 of the pass can get both results from one `frozen_residual` evaluation (at `cells` or `domain`). Otherwise it uses separate evaluations for the residual and frozen observeds. The first pass skips only the results already cached at its starting iterate. If the warm-start evaluation cached only the observeds, the first pass still evaluates the residual. A snap can add one evaluation for the frozen observeds at the snapped iterate.

### 3.4 Grouped subcycles

A failed invocation contributes the work it reached, including accepted substeps, started trials and lock-step rounds. Groups after the one that failed may have started before it failed when the groups run on several threads or as lanes, and have not started when they run one after another. So the counts of these groups in a failed invocation depend on how the groups ran. Those of an invocation that succeeds do not.

| Field | Meaning |
|---|---|
| `groups` | the subcycle's groups |
| `substeps` | accepted substeps, summed over the groups (two per accepted pair under `tolerance`) |
| `rejected`, `trials` | under `tolerance`, rejected trials and trials (spec/methods.md §18.3), summed over the groups |
| `rounds`, `round_lanes` | lock-step rounds of the groups run as lanes (D232) and the lanes they served (so `round_lanes / rounds` is the mean lanes per round); `0` where the groups run one at a time |
| `substeps_by_group`, `rejected_by_group`, `trials_by_group` | the same per group, in group order |

### 3.5 Documents

A **document's name** is its file name in the plan's `derived/` directory without `.esm`, for example `mesa.residual` or `gaschem.jacobian`. A program a runtime derives from a plan document (its switching functions, or a copy with switching shifts, spec/methods.md §16.2) is counted under that document's name.

| Field | Meaning |
|---|---|
| `document` | the document's name |
| `at` | where it was evaluated: `domain` (the whole domain), `cells` (with a cell program, at some cells: a group's, D196, or a relax pass's, D190), `lanes` (with a lane program, for a batch of lanes, D231, D232) or `lane build` (building the lane programs, once per document and cell sets) |
| `evaluations` | its evaluations there |
| `served` | at `cells`, the cells evaluated, summed over the evaluations; at `lanes`, the lanes; `0` otherwise |
| `seconds` | their wall time, the caller's use of the result included |
| `in_groups`, `reason` | at `domain`, when some of the evaluations were made inside a subcycle's group: how many, and why the document was not evaluated at the group's cells, each different reason once (spec/methods.md §18.5, D288) |
| `host_columns`, `host_reason` | for a document that the columns of a lift evaluate for the host (spec/partitioning.md §3.6), in the Rust runtime: the columns of its calls, or why no program holds the inputs of several columns |

A lane's evaluation in a lock-step round counts once at `cells` (the lane's own), and the batch's lane-program call counts once at `lanes`.

### 3.6 Segments

A device stepper (spec/device.md §13, D302) times its program calls, not the nodes inside them. `segments` has one row per call, in the order made. A report without the key is unchanged, so `version` stays `1`.

| Field | Meaning |
|---|---|
| `run` | the index of the forward run the call belongs to, from 0 |
| `macro_steps` | the macro steps the call completed |
| `seconds` | the call's wall time, from its start until its results are ready, compilation not included |

## 4. The table

Both runtimes print a report as the same table: a header (runs, macro steps, seconds, allocation, and the share of the runs' time accounted for by the layout roots), the schedule nodes as a tree with their invocations, time, own time and share of the runs' time, then the leaves, solves and grouped subcycles with their counts, and the documents by time. For reports with several layouts, the table labels schedule trees and their detailed rows with the first 12 characters of the layout ID.

## 5. Comparing two reports

`tools/profile_diff.py <a.json> <b.json>` prints every count that differs between two reports, keyed by section, layout and path (or document and place), and field, and the rows only one report has. Times are not compared. It exits with status 1 when a count differs.
