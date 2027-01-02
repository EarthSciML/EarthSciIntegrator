---
title: "The tape and checkpoints"
---

**Status:** M1 draft, 2026-10-23. Normative for both implementations. M1 covers single-rank, single-shard runs (`dt_scope: global`); shard compositions and per-cell step counts are added at M3 (spec/partitioning.md §11), forcing epochs with the adjoint at M4, and the checkpoint schedule's execution at M4 (D34).

The tape is the record of a forward run that the adjoint replays (architecture §10). Every tape entry is a constant of the frozen-tape map the adjoint differentiates (spec/adjoint.md §2.2). This chapter defines what the tape holds, how it is keyed, what a checkpoint holds, and a serialized form for tests.

## 1. Invocations

The schedule interpreter advances the model by **invocations**: one call of one schedule node over one interval. An invocation is identified by its **path**:

```
<macro step index> / <node id> [ #<occurrence> ]
```

- The macro step index counts from 0.
- The node id is the resolved schedule's (spec/plan.md §3); before M2, the interpreter assigns ids by the same rule (`root`, `root.0`, …): children of `sequence` and `strang` are numbered from 0 (a `coupled` node has operators, not children), and the child of a wrapping node is named by the node's key (`root.1.subcycle`, `root.every`).
- `#<occurrence>` counts, from 0, the invocations of the same node within the same macro step: the two halves of a `strang` child, a `subcycle` child's substeps, and a leaf inside either. It is omitted when 0.

Invocation order within a macro step is the execution order. Paths and order are the same in every implementation for a given run config, because the schedule's structure, not the step sizes, determines them, except for adaptive `subcycle`, whose substep count is itself recorded.

## 2. What is recorded

| Node | Recorded per invocation |
|---|---|
| `leaf`, `coupled` | `t`, `Δ`; for a `coupled` node with algebraic operators, the unknowns its consistent initialization converged to and the iterations it took (spec/methods.md §14.4); the accepted steps as a list of `(t_n, h_n)`; counts of accepted and rejected steps; the return code. Under `dt_scope: cell` per-cell counts and codes instead of steps, and under `shard` per-shard steps and compositions (spec/partitioning.md §11). For SDIRK and IMEX leaves, nothing about Newton iterations: the adjoint differentiates the converged stages (spec/adjoint.md §4.3). |
| `subcycle` | the number of substeps and, under `limits`, each substep's size and the limit that set it. With `group` or `tolerance` (D196), also `groups`, the number of substeps each group took, in group order (spec/methods.md §18.4; one entry without `group`); the number of substeps is their sum. The records of the nodes inside are those of each group's kept substeps, group by group; a rejected substep pair's, and the single substep a pair is compared with, are not on the tape. |
| `every` | whether it fired, and Δₑ when it did (spec/run-config.md §4.9). |
| `map` | the mask of discrete decisions the map recorded (operator-interface.md §7) and its evaluation time if it differs from the interval start (run-config.md §4.9). |
| `solve` | the converged unknowns and the `recover` actions taken (M4b); with a bounded unknown, the active set (below); with a `relax` method's `last_pass`, the values it set (below, D221). |
| macro step | `t`, `Δ`, and the reason string for Δ (spec/run-config.md §5): under a fixed `step.dt`, `step.dt`, or `tstop` when the step was shortened to a tstop. Every record, a `subcycle`'s, an `every`'s and a macro step's included, follows the records of the invocations inside it. |

**Forcing epochs** (D286). A run whose `adjoint.wrt` has `forcing:` entries records its epochs once, before its first invocation (spec/operator-interface.md §8.4.3): per epoch $k$, its start $B_k$ and, per matched discrete data-fed parameter, the anchors of the records its buffer holds, the record at or before $B_k$ and, with `records` 2, its successor, each as the time EarthSciAST's provider gives it (spec/operator-interface.md §8.4.6), converted to model time. A `const` parameter records nothing: it has one record. Other runs record no epochs, so reading data costs them nothing more. The reverse pass takes the slot-to-record map of spec/adjoint.md §6.3 from these records: a runtime that reads the anchors again from its providers when the pass starts checks that they are the recorded ones and refuses the gradient otherwise, so the map is a constant of the tape.

Clip masks under `domain.on_violation: "clip"` are recorded with the leaf step that clipped. In the serialized form (§5) a leaf record carries `"clips": [[k, [i, ...]], ...]`: the 0-based index $k$ of the accepted step in the record's `steps`, and the ascending 0-based indices $i$, into the leaf's state vector, of the DOFs that step clipped. Steps that clipped nothing are omitted, and so is `clips` when no step clipped. Rejected steps leave no record beyond the rejected count (spec/adjoint.md §2.2).

A `solve` with a bounded unknown records its active set as classified at convergence (spec/run-config.md §4.10, D95): per bounded unknown, the ascending 0-based element indices at its lower bound, at its upper bound, and the degenerate ones among those. In the serialized form (§5) the record carries `"active": {"<unknown>": {"lower": [i, ...], "upper": [i, ...], "degenerate": [i, ...]}}`, an empty list omitted and an unknown with all three empty omitted. The adjoint differentiates on this set, not on one it recomputes (spec/adjoint.md §4.6).

A `solve` whose `relax` method has `last_pass` (spec/methods.md §15.9, D221) records the values it set: `"last_pass": [v, ...]`, each target's observed at the elements the node sets, column-major, targets in code-point order. The elements are all of the target's, and in a subcycle's group only the group's, so that a cell's record does not grow with the domain. No runtime replays a solve inside a grouped subcycle (`unsupported_subcycle_adjoint`), so nothing reads a group's values back yet. A replay refuses a record with another number of values, and sets the targets from it, since the iterate the last pass started from is not recorded. The key is omitted when the method has no `last_pass`.

Stage values are **not** on the tape. The adjoint recomputes them by replaying each leaf invocation from its starting state with the recorded `(t_n, h_n)` (architecture §10, step 2).

## 3. Replay

Replay re-executes an invocation with the step sequence taken from the tape instead of the controller: the controller is not consulted, and each `h_n` is used as recorded. Under D10 a replay from the same starting state reproduces every stage and every accepted state bitwise (on a device stepper, to tolerance: spec/device.md §9). The conformance check `replay` (spec/toy-problems.md §2.1) verifies this.

*Informative.* Architecture §10 also allows replaying with the controller on, verified by step counts, which is what makes per-cell step sizes cheap to tape at M3. At M1 the recorded sequence is used.

## 4. Checkpoints

A checkpoint is taken at a macro-step boundary and holds everything needed to resume the forward run bitwise:
- the full state $u$ of every leaf, in each leaf's element type;
- per leaf (per shard or cell under `dt_scope: shard` or `cell`), the whole persistent state of spec/methods.md §8.6: the proposed next step, the controller's error history ($E_{\text{old}}$ or the PID history), and whether it has accepted a step (which decides between `qmax_first_step` and `qmax`). The Newton iteration keeps no state across step attempts (spec/methods.md §5.2, D63), so nothing of it is checkpointed;
- per leaf or split-explicit node with frozen `every` entries, each entry's held tendency (spec/run-config.md §4.6, D145);
- the parameters, when maps with parameter targets have changed them (spec/run-config.md §3.2, D146);
- per `every` node, the time of its last firing;
- per `solve` node, the warm start (M4b);
- the macro step index and time.

Under `dt_scope: global` nothing else crosses a macro-step boundary: a leaf's first-same-as-last value and its divided-difference history are invalid at entry to every invocation (spec/methods.md §3.3, §5.5), a `split_explicit` node's held, lagged, carried, averaged and `step_start` values live within one of its steps (spec/methods.md §17), and a switching site's mode is set at each invocation's start (D180). So a run resumed from a checkpoint is the rest of the uninterrupted run, bit for bit; the conformance check `replay` resumes from up to five checkpoints of each case and compares every later checkpoint, the tape, the outputs and the step counts (D198).

Restart (architecture §11) uses the same checkpoint contents, written to disk as a restart file (§6). Adjoint runs currently record a checkpoint at every macro-step boundary. The planner's checkpoint schedule (D34) replaces this cadence at M4.

Forward-only runs default to keeping just the initial and final checkpoints and discard each macro step's tape records after counting its accepted and rejected steps (D192). A schedule driven by state-dependent step limits keeps only its current boundary and reason during the run. Fixed-step schedules and saved outputs follow their own lifetimes. For later replay or inspection, set `RunSpec::history = true` in Rust or pass `history=true` to Julia's `forward!`. Adjoint runs record the full history automatically. Rust replays also record the full history.

By default the full history is stored in memory. To stream the checkpoints to disk, set `RunSpec::checkpoint_dir` to an existing directory in native Rust, or pass `checkpoint_dir` to Julia's `forward!`. Both options enable history and write the checkpoint payloads to a run-local scratch file. The tape and checkpoint index stay in memory. In Rust, `ForwardRun::checkpoint_count()` and `ForwardRun::checkpoint(index)` work with either storage mode, and the scratch file is released when the last copy of the result is dropped. In Julia, index `run.checkpoints` as usual, and keep the scratch directory available until the run's checkpoints are no longer needed. Julia removes the file on normal process exit.

## 5. Serialized form

For tests and debugging, an implementation can write its tape as JSON Lines, one object per invocation in execution order:

```json
{"path": "0/root.0", "node": "leaf", "t": 0, "dt": 0.025, "steps": [[0, 0.0125], [0.0125, 0.0125]], "accepted": 2, "rejected": 0, "retcode": "Success"}
{"path": "0/root.1", "node": "map", "t": 0, "dt": 0.025, "mask": []}
{"path": "0/root.2", "node": "solve", "t": 0, "dt": 0.025, "z": [0.25, 0.0], "iterations": 1, "recover": [], "active": {"Box.z": {"lower": [1], "upper": [0]}}}
{"path": "0", "node": "macro", "t": 0, "dt": 0.025, "reason": "step.dt"}
```

A run that records forcing epochs writes them first, as one object: `{"path": "epochs", "node": "epochs", "epochs": [{"t": B_k, "records": {"<parameter>": [a, ...]}}, ...]}`, epochs ascending, parameters in code-point order, each list one or two anchors in model time.

- A `solve` record carries the converged unknowns `z` in the plan's DOF order, the iterations of the attempt that converged, the `recover` actions taken in order, each named by its key (`underrelax`, `scale_param`, `revert_warm_start`, `method`; D125), and `active` (§2), each bound's element indices 0-based within the unknown.
- A `map` record's `t` gives the invocation's interval start, which an adaptive subcycle can read as its substep boundary. When the map evaluates at a different time, the record carries `eval_time`. Replay uses `eval_time` when present and `t` when it is absent, including in tapes written before maps under `every` used the current invocation's time.

- Numbers are written in shortest round-trip form, so a tape read back is bitwise the tape written. JSON numbers cannot hold NaN or infinities, so these are written as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`; `"NaN"` reads back as the canonical quiet NaN.
- The macro-step record follows the invocations of its step.
- The form is for comparison and diagnosis. Implementations need not hold the tape in this form in memory.
- Cross-language comparison of tapes is by path and count, not by value: step sizes agree across languages only to tolerance (D10).
- A `dt_scope: cell` leaf's record (spec/partitioning.md §11) writes `"steps": []`: it records per-cell counts in `cells`, not steps. Readers MUST accept an empty `steps` list, and with `cells` present MUST NOT read it as a leaf that took no step.

## 6. Restart files

A restart file (spec/run-config.md §7.3, D198) is a checkpoint written to disk at a restart time, with what a resumed run needs besides it. It is one MessagePack map with named fields (Rust `rmp_serde::to_vec_named`), version 1:

| Field | Contents |
|---|---|
| `format`, `version` | `"earthsci-integrator-restart"`, `1`. A reader refuses any other. |
| `esm_integrator` | The spec version of the run that wrote it, which must be the reader's. |
| `element_type` | `"f32"` or `"f64"`, the state's element type; a run of another type refuses the file. |
| `tspan` | $[t_0, t_f]$, which must be the resuming run's bit for bit. |
| `macro_dt` | The fixed macro step, NaN under `step.limits`, which must be the resuming run's bit for bit. |
| `algs` | Each leaf's node id and method, in schedule order, which must be the resuming run's. |
| `times` | The restart times of the run that wrote it. Under `step.limits` those up to the file's time must be the resuming run's, since they are tstops. |
| `plan_sha256` | The plan's identity, or nil for a run built without a plan: the lowercase hex SHA-256 of `plan.json`'s content, as the runtime parsed it and wrote it back compactly, without `restart.from` and `inputs.run_config.sha256`, the two fields that differ between jobs of one run when only `from` is edited. It covers the model's hash, the resolved schedule with its methods and tolerances, the step, the outputs, the restart directory and times and every derived document's hash. It must be the resuming run's (`restart_run_mismatch`). |
| `stops_sha256` (Python) | Lowercase hex SHA-256 of the sorted, distinct integration stops after the start through the checkpoint, including fixed macro boundaries, as little-endian binary64. This must match on resume because `saveat` can change the steps without changing the plan. |
| `sha256` (Python) | The last entry holds the binary SHA-256 of all bytes preceding its key, including the map header. The reader checks it before reopening any stream. |
| `start_sha256` | The lowercase hex SHA-256 of the run's initial state and parameters as the caller gave them at $t_0$ (each list's length as a little-endian u64, then each element's bits as a little-endian u64), which must be the resuming run's (`restart_run_mismatch`). The checkpoint's parameters replace the run's only after this check. |
| `compiler` | The effective compiler for plan documents (`native` or `xla`, D237). It must match the resuming run's compiler before output streams are reopened (`restart_run_mismatch`). Older files without this field imply `native`. |
| `checkpoint` | The checkpoint of §4 at the restart time: the index $k$ of the macro step that starts there and its time, the state, each leaf's persistent state, the parameters and each `every` node's last firing. Under `dt`, the resuming run's boundary $k$ must be that time bit for bit. |
| `accepted`, `rejected`, `rhs_calls` | The run's counts up to the restart time, which the resumed run continues. |
| `sinks` | Per output stream, its store `path`, `group` and `records`, the records committed at the restart time (the initial one included), which must equal the resumed run's own count. |

Every number is binary64 or the state's element type and is written exactly, so a checkpoint read back is bitwise the one written. Maps are written in key order (the checkpoint's `every` by node id), so the same checkpoint is always the same bytes.

Before a restart file is written, every file and directory of each output stream is synced to disk, then the restart file is written under a temporary name, synced, renamed and its directory synced; so a restart file on disk never counts records that are not. EarthSciIO's writer does not sync, so the runtime walks each stream's directory itself. Should a stream still hold fewer records than the newest restart file counts (a store from before this rule, or a file system that lost writes), a run under `from: "latest"` warns and tries the next older restart file, down to the oldest; a store behind every restart file, or behind the file a `from` path names, is refused. A restart file is read by the implementation that wrote it: step sizes agree across languages only to tolerance (D10).
