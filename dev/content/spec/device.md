---
title: "Device steppers"
---

**Status:** draft, 2026-12-24 (D292–D302). Normative for any runtime that offers a device stepper (D296). No runtime conforms to it yet: the Python runtime (D292) is planned against it, and Rust's `xla_step` backend predates it and adopts it later (§17 lists where it differs). The Julia runtime has no device stepper. Background: architecture §7.8 and the design note [`../docs/design_whole_step_xla.md`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/docs/design_whole_step_xla.md).

A device stepper runs a plan's schedule as compiled programs on one device, an accelerator or the CPU seen through the same compiler. It computes what the other chapters specify: the methods, controllers, combinators and solves are those of [`methods.md`](/spec/methods/), [`run-config.md`](/spec/run-config/) and [`partitioning.md`](/spec/partitioning/), unchanged. This chapter says when the host and the device meet, what a program takes and returns, how failures are handled without a host stepper, and how closely its results agree with others'. Where another chapter fixes the order or the rounding of an operation, or requires equal bits, §6, §7 and §15 say what holds for a device stepper instead.

## 1. Scope and terms

| Term | Meaning |
|---|---|
| **device** | The one accelerator, or CPU, that holds the run's state and runs its programs. |
| **device program** | A compiled program that runs on the device without returning to the host until it ends. |
| **device stepper** | A stepper in which every construct of the schedule is part of a device program. |
| **host stepper** | A stepper that interprets the schedule on the host (the Julia runtime's, and Rust's under `backend: "host"`), whatever compiler evaluates its documents. |
| **macro-step stop**, or **stop** | A time at which the host has something to do: the run's start, a forcing epoch's start (spec/operator-interface.md §8.4.3), an output time, a restart time, a stop time the caller requests, and $t_f$. Every stop is a tstop (spec/run-config.md §5), so it falls on a macro-step boundary, or inside the macro step of a root `leaf` or `coupled` node that lands on tstops itself. A tstop that needs nothing from the host is not a stop. |
| **segment** | The part of a run that one call of a device program advances (§3). |
| **carry** | The values a device loop passes from one iteration to the next: state, times, controller state, counters. |
| **record buffer** | A device array of fixed capacity that a segment fills with tape records (§9). |
| **status word** | The small fixed-size value a segment returns to say how it ended (§8.3). |
| **reference-order configuration** | An optional configuration with multiply-add contraction off and reductions in the host's order (§6.3). |
| **the written tolerances** | The tolerances a conformance case, a check or EarthSciAST's fragment contract states for the comparison at hand (§15). |

- **One device per run.** Running one plan on several devices is outside this chapter. Lane index tables and forcing are program inputs (§3.1), so that the cell axis can be divided among devices later without changing what a program is.
- **What is covered.** Everything a host stepper runs: every method, combinator and solve, the tape, replay, the discrete adjoint, restart and the profile. Forward sensitivities are outside this chapter.
- **What is refused.** A device stepper that does not implement a construct the plan uses refuses the run before its first step, naming the construct (spec/run-config.md §7.5). It MUST NOT run part of the schedule on the host.

## 2. The host contact rule

The host acts on a run only at stops (D293). At a stop it:

1. reads the status word of the program call that ended there, one per call;
2. downloads the fields an output due there asks for (§11), any record buffers (§9), and the checkpoint contents when a restart file is due (§12);
3. uploads the next forcing epoch's buffers, and the inputs of the next segment.

Nothing crosses between host and device per macro step, per step, per stage or per iteration. In particular no accept or reject decision, convergence test, limit, solve or fallback is made on the host.

The state stays on the device from one segment to the next. A runtime MUST NOT download and upload it between segments except where §8.4 allows a host replay.

A segment that ends early (§3.3) is the one contact away from a stop. It is bounded by the capacities of the program, not by the number of steps, and transfers only what §3.3 names.

A transfer MAY overlap a running segment: a runtime may upload epoch $k+1$ while the segment of epoch $k$ runs, or finish a download after the next segment has started. A running program cannot see it. The program that reads uploaded data MUST start after its transfer ends, and a download MUST give the values of the stop it belongs to.

## 3. Segments

### 3.1 Inputs and outputs

A segment program is a pure function. Its inputs are:

| Input | Contents |
|---|---|
| state | the model state $u$ in canonical order, and every part of a checkpoint that a next macro step reads (spec/tape.md §4): each leaf's, shard's or cell's persistent controller state, held tendencies of `every` entries, last firing times, warm starts, the macro step index and time |
| parameters | the scalar parameter vector, and the values of array parameters (spec/operator-interface.md §8.2) |
| forcing | the buffers of every forcing set a call in the segment can take, constant data included. By spec/partitioning.md §7 that is the set of the segment's epoch and, when the segment ends at an epoch's start $B_{k+1}$, epoch $k+1$'s, which the right-end stages read (spec/operator-interface.md §8.4.1) |
| step controls | the stop, the tstops before it, the number of steps, and the step and stage times a fixed-step schedule takes as data (§5.1) |
| index tables | the cells or columns of each lane, and the shard compositions |

At a stop inside a macro step, the returned state also carries the live root invocation on the device. The next call resumes it with the same macro-step end, per-unit progress, method and divided-difference history, switching modes, controller state, counts and remaining attempt budget. It keeps the original macro-step start state and time for §8.2 across all such stops. Only completion of the invocation commits the macro step. This carry is never a restart file.

Its outputs are the new state (the same parts), aggregate counts, any requested record buffers with their fill counts, the values §11 names, and the status word.

The number of steps is an input, or follows from the carry. It is never fixed by the compiled program.

### 3.2 What a compiled program may depend on

A compiled program MAY hold as constants what the plan fixes: the schedule, coefficients, tolerances, shapes, storage patterns, elimination orders. Every value that can change during a run or between runs of a loaded plan (state, parameters, array parameters, forcing, times, lane index tables, shard compositions) MUST be an input. So a forcing refresh, a change of parameters (D218) and a re-sharding (spec/partitioning.md §6.2) never recompile.

Shapes are static. Capacities (lanes, record buffers, step data) are fixed when the program is built, and are run-time options of the runtime (§14.2).

### 3.3 When a segment ends

A segment runs until the first of:

1. it reaches its stop;
2. a record buffer is full (§9), or the step data of a fixed-step schedule (§5.1), whose capacity is fixed too, runs out;
3. a fault with no specified recovery (§8.2).

An early end for reason 2 loses nothing: the host drains the buffers, supplies the next step data, and calls the program again from the state it returned. The run is the one a program of larger capacity gives, to the written tolerances (§15). Such an end falls only on a macro-step boundary. For the capacity rules below, an interior stop splits a root invocation into pieces. Apply the rules to each piece as a whole, using the continuation of §3.1 at its start. A piece starting at an interior stop always starts with empty buffers, so if it overflows, retry from that stop with larger capacity or refuse the run. Never repeat an output.

- A macro step whose records do not fit in what is left of a buffer is rolled back: its work and its records are discarded, and the segment ends at the boundary before it. The next call takes that macro step again, with empty buffers.
- The host passes step data for whole macro steps only.
- A macro step that does not fit an empty buffer, or whose step data exceeds the capacity, needs a program of larger capacity. The runtime builds one, or refuses the run naming the capacity. It never drops a record.

## 4. Documents

- A document enters a device program only as an **emission fragment**: EarthSciAST emits the document's operations into the caller's program from inputs the caller supplies (EarthSciAST API_SPEC §5.8). The integrator never sees inside a fragment, and never writes a document's arithmetic itself. This holds for every derived document of a plan: right-hand sides, Jacobians, time derivatives, maps, limits, residuals, held, lagged, kept, invariant, switching, observed and adjoint-product documents.
- A fragment takes every run-time value as an argument: the state, the states the leaf does not advance, the parameters, the time (one per lane where lanes apply), the forcing buffers, the lane indices, and the step size where the document reads it. It MUST NOT capture one as a constant.
- A fragment's fail-closed checks (a computed subscript out of range, for example) come back as values, which the program turns into faults (§8.2). A check in a lane program comes back per lane (§7). A document with a check that has no device form is refused.
- Derivatives come only from the plan's derived documents (D294). A runtime MUST NOT obtain a derivative a run uses by automatic differentiation of its programs. Tests MAY, as an independent check (§16).
- Matrix storage, the canonical order and the accumulation of an operator's calls are those of spec/operator-interface.md §2–§4 and §8.2. How a program lays out values it does not return is its own.

## 5. Times and loops

### 5.1 Step and stage times

- **Fixed-step schedules.** Where the sequence of steps does not depend on the state, the host computes every step size, step time, stage time and substep time, by the formulas and in the order spec/run-config.md §5 and spec/methods.md §10, §17 give, in f64, and passes them to the program as data.
- **Adaptive schedules.** Where a step depends on the state (an adaptive leaf, `limits`, an adaptive `subcycle`), the program computes the times in f64 with the same formulas: the stop rule, the proposal's rounding and the exact landing of spec/methods.md §8.6 and §10 included.

A schedule may hold both kinds. The compiler may round a time computed in a program differently from the host's value of the same formula (§6.2), so no decision of a device stepper may depend on the two being equal. Which forcing epoch a call takes, whether an `every` entry fires, whether a step lands on a stop, and which output a state is sampled for MUST be decided by counters, by flags the host passes or the program carries, and by the stop rule's own tolerance (spec/methods.md §10). A step that lands on a stop takes the stop's time as the host passed it, not a sum.

### 5.2 Loops and unrolling

- The loop over the steps of a segment is a device loop, so that the number of steps is never compiled in (§3.1).
- A loop whose length depends on values (step attempts, Newton iterations, line-search trials, `recover` attempts, location iterates) is a device loop bounded by the limit the specification gives it.
- A loop of fixed length (stages, a `split_explicit` node's substeps, pivots, levels) MAY be unrolled or emitted as a device loop. The choice is the runtime's, for compile time and program size. The two forms agree to the written tolerances.

*Informative.* A compiler that fuses operations may recompute a long dependency chain once per consumer. Rust's backend met this in the θ-step's elimination and cuts it into pieces the compiler does not fuse across (D204, D205). Such grouping changes no operation and no order.

## 6. Arithmetic and reductions

A device stepper evaluates the formulas of the other chapters in the precision they give. The order of its reductions and the contraction of its arithmetic are its own, within this section.

### 6.1 Reductions

- Each reduction over floating-point values (the norms of spec/methods.md §7, the solvers' norms and dot products, the sums over cells of spec/partitioning.md §5 and spec/adjoint.md §6.4) is taken in a fixed order that depends only on the number of its terms, never on timing. So a program is repeatable (§15). The order is the runtime's own choice, for example a balanced tree, and the runtime documents it. This replaces the sequential orders of those sections for a device stepper only.
- Padding and masked terms contribute nothing: they enter a sum as zeros, and $N$ in a norm is the number of the unit's own terms.
- Integer counts, and the minimum or maximum of floating-point values, are exact under any order. A minimum or maximum that must propagate a NaN does so as the rule that uses it says (spec/methods.md §9, for example).
- A term whose coefficient is zero is skipped, as spec/methods.md §3.1 says, so a non-finite value it would multiply never reaches the sum. That is a rule about values, not about rounding.
- A reduction inside a document has the order EarthSciAST's fragment contract gives it.

### 6.2 Contraction

Whether a multiply and an add are fused is the compiler's choice. The rules of spec/methods.md §3.1 and §7 and spec/partitioning.md §3.1 rule 3 against contraction do not bind a device stepper.

### 6.3 The reference-order configuration (optional)

A runtime MAY offer a configuration with contraction off and every reduction in the host's order, and MAY claim in it bitwise agreement with its own host stepper. Rust's `xla_step` does (D202). No runtime is required to, and no conformance check requires it. Two causes of a remaining difference are known: elementary functions (`exp`, `pow` and so on), whose rounding no chapter fixes, and a device compiler that flushes subnormal numbers to zero (D205).

## 7. Lanes

Leaves under `dt_scope` `cell` and `shard`, and the groups of a grouped subcycle, run as lock-step batches of lanes. The contract is spec/partitioning.md §2.3–§2.4 and §3, except that a device stepper follows this section in place of the rules of §3.1 there:

- **Per-lane control state.** Each lane keeps its own time, step size, controller state (spec/methods.md §8.6), first-same-as-last value, solver iteration state, counts and return code. For a batch of leaves, one iteration of the batch's loop is one step attempt of every active lane; for groups whose child is made of several nodes it is a node round (spec/partitioning.md §3.5). A lane accepts or rejects by a select on its own values, and success of a factorization or a solve is a value per lane.
- **No arithmetic across lanes.** No reduction runs across lanes, with one exception that no lane's values see: whether any lane is still active, which ends the loop.
- **Inactive lanes.** A lane that has reached its end or failed is frozen: its state and records keep their values whatever the batch goes on to compute. A frozen or padding lane holds finite valid inputs (as rule 2 of spec/partitioning.md §3.1 asks). A failed check, a rejection or a count in one is ignored.
- **Agreement.** A lane's result is the result of its cell, shard or group run alone, to rounding, whatever the lane capacity, the padding, the lanes that share its batch, its position and the order of work. It is not promised bit for bit: a compiler may contract, or evaluate some lanes of a batch with other instructions, differently by batch size and position (D298). A rounding difference can change an accept or reject decision, and with it a lane's counts (§15).
- **Lane programs.** A device stepper relies on EarthSciAST's lane programs agreeing with the whole-domain program at the lane's cell to the fragment contract's tolerance, not bit for bit as rule 4 of spec/partitioning.md §3.1 has it for a host stepper.
- **Failures.** A lane's failure, counts and return code are its own: they follow from its own values, and no other lane's failure changes them. A lane that fails does not stop the others. The batch runs until every lane has ended, and the invocation's code or error is then the first in canonical order (spec/partitioning.md §2.3). Because checks come back per lane (§4), a failed check fails only its own lane, which is what rule 5 of spec/partitioning.md §3.1 requires, and no call has to be evaluated again lane by lane.
- **Compaction and refill.** A program MAY, between iterations, scatter retired lanes back, move active lanes together and refill free lanes from the shard's queue. It does so on the device, by gathers over index tables. It MAY instead leave retired lanes frozen until the batch ends. The choices agree to the written tolerances.
- **Capacity.** The lane capacity is fixed per compiled program. The plan's `lanes`, when present, is the capacity asked for (spec/partitioning.md §10). Otherwise the runtime chooses.

Under `global` the whole leaf shares one controller and its cells are batched only as data: spec/partitioning.md §2.2 holds, with the norm's sum as in §6.1.

## 8. Recovery and faults

### 8.1 Recovery is in the program

In a runtime without a host stepper, every recovery the specification defines is part of the device program (D297):

| Recovery | Where specified |
|---|---|
| Reject and shrink: a non-finite error, a domain violation, a Newton failure ($h/2$), a singular $W$ | spec/methods.md §8.5 |
| The retry with the original matrix after row equilibration | spec/methods.md §4.2 |
| The pivoted fallback of a block reduction whose factors are not accepted, and the dense fallback of a bordered column | spec/operator-interface.md §8.3, spec/methods.md §4.2 |
| The second solve of a leaf's `gmres` with its `fallback` preconditioner | spec/methods.md §4.5 |
| The shifted retry of a Newton system | spec/methods.md §15.3 (D235) |
| The `recover` ladder of a `solve` node | spec/methods.md §15.7 |
| Rejected trials and located switches | spec/methods.md §16.6, §18.3, §18.6 |

Each is taken for the lane or block that needs it, under the condition its section gives, and gives the values that section gives. A program MAY compute both the ordinary result and the fallback and select one. A failure, a check or a count in the result that is not selected is then ignored: only what a host stepper would have evaluated can fail a run.

### 8.2 Faults

A **fault** is a failure with no specified recovery left: a return code of spec/methods.md §12 other than `Success`, or a failed fail-closed check of a document. It ends the segment and the run. The host reads the status word, drains any record buffers, and reports the failure with the specification's return code, naming the node and, under `cell` or `shard`, the unit. A check's failure is an error rather than a code and takes precedence as spec/partitioning.md §2.3 says.

**What a failed run returns** (D301). The caller gets:

- the state and the time after the last completed macro step, or the run's initial state and $t_0$ when none completed. Nothing the failed macro step did is in it, the leading nodes of `step.after` included, so a program keeps the state its current macro step started from;
- the return code, or the check that failed;
- the failing node, and the unit under `cell` or `shard`;
- the time of that node's last accepted step, or the start of its invocation when it accepted none.

Outputs written before the failure stay.

*Informative.* The host runtimes differ today, and adopt this rule when they adopt the chapter. Julia returns the run with the code, a message naming the node and its invocation path, and the state at the start of the failed macro step, or after the leading nodes of `step.after` when a later part of the step failed; it gives no time. A failed check is thrown instead, with no state. Rust returns an error whose message names the node, the code and the path, with no state, time or outputs; records already streamed to a store stay there.

### 8.3 The status word

The program returns one status word per call. It MUST tell the host:

- how the segment ended: at its stop, early (§3.3) with a full record buffer or no more step data, or with a fault;
- for a fault, the return code or the kind of check;
- for a fault, what the error names: the schedule node, the document of a failed check, and the cell, shard, group or element where the section that defines the failure names one;
- for a fault in a node, the time of its last accepted step (§8.2);
- the macro step index and time the returned state stands at.

The layout is the runtime's own, and the runtime documents it. No other runtime reads it.

### 8.4 Replay on a host stepper

A runtime that also has a host stepper MAY handle a condition its program does not by replaying the call on the host stepper (D202): it discards the call's result, takes the state the call started from, runs the same steps on the host stepper, and uploads the state they reach. The result, or the error, is then the host stepper's. The runtime MUST report and count every replay, since the results of those steps have the host's rounding. A runtime without a host stepper has no such alternative, and §8.1 holds.

## 9. The tape and replay

- **History.** Only records retained under spec/tape.md §4 occupy record buffers and count toward their capacity (§3.3). A forward-only run without history aggregates accepted and rejected counts on the device, keeps the initial and final checkpoints and supplies requested outputs, restarts and profile data. It MUST NOT require a step tape or transfer discarded records. With no buffered records there is no drain or record-capacity limit.
- **Record buffers.** For full history a segment writes what spec/tape.md §2 records into record buffers of fixed capacity: accepted steps, counts, return codes, per-cell and per-shard records, converged unknowns, active sets, `recover` actions, clip and map masks, switching modes, macro-step sizes and reasons. The checkpoints of a run that keeps its history (spec/tape.md §4) are records too. The host drains the buffers at the end of the segment and writes the tape's paths and order (spec/tape.md §1). Across interior stops the host stages the pieces of one invocation under its original path, committing them once on macro-step completion and discarding them on fault. The form in the buffers is the runtime's own.
- **A full buffer** ends the segment early, at a macro-step boundary, by the rules of §3.3. No record is lost or overwritten, and the run goes on after the drain.
- **Rejected steps** leave only their count, as on a host.
- **Replay** (spec/tape.md §3) is the same schedule with the step sequence as an input in place of the controller. It takes the recorded steps and decisions exactly, and reproduces the recorded run's accepted states to the written tolerances, since a replay is usually another compiled program than the forward one. For the same reason a replay does not rerun a controller and compare its counts, as spec/partitioning.md §11 has it for `cell` scope: a device stepper that replays such a leaf keeps each cell's steps in its records. The serialized tape (spec/tape.md §5) still holds the counts only.

## 10. The adjoint

The discrete adjoint is spec/adjoint.md's, over the frozen tape. A device stepper runs the reverse sweep as device programs too, one call per reversed segment, under the rules of this chapter: the host contact rule, documents as fragments, recorded steps and decisions as inputs, sums as in §6.1. Its vector–Jacobian products and second-order products are the plan's derivative documents and the per-method steps of spec/adjoint.md §4 and §5, never automatic differentiation of the forward program (§4). The transposed solves use the factors the method's section names.

## 11. Output, integrands and observed values

- At an output time the host downloads only the fields the outputs due there ask for (spec/run-config.md §7.3), and nothing when none is due. A run that reports its whole state downloads its whole state.
- Observed values an output or a driver asks for are evaluated on the device, from the observed document (spec/operator-interface.md §8.5), at the state of the stop.
- Integrands and `output.accumulators` are integrated states (D26) and live in the carry like any other.
- Writing a store is the host's work, and MUST NOT change what the device computes.

## 12. Restart

A restart time is a stop at a macro-step boundary. The host downloads the checkpoint contents of spec/tape.md §4 there and writes the file of spec/tape.md §6. A run resumed from it is the rest of the uninterrupted run bit for bit, under the conditions of spec/run-config.md §7.3 and the condition of §15: the same compiled programs, device and thread count.

A restart file is read by the implementation that wrote it (spec/tape.md §6), a device runtime's included. Beside the fields of spec/tape.md §6, a device runtime's file records the kind of device and, in a runtime that offers more than one configuration (§6.3), the configuration. Resuming on another kind of device or in another configuration is refused (`restart_run_mismatch`), as spec/tape.md §6 refuses a file written under another `compiler`. Resuming with another thread count is allowed, and the run then agrees with the uninterrupted one to the written tolerances.

## 13. The profile

A device stepper reports the run profile of [`profile.md`](/spec/profile/):

- **Counts are exact.** Steps, rejections, Jacobians, factorizations, iterations, trials and substeps are counted in the carry, and mean what spec/profile.md §3 says. Counts of batched work count active lanes only: `served` at `lanes` is the active lanes, and a call with none is not an evaluation. The work of padding and frozen lanes, and of results that are not selected (§8.1), is not counted.
- **Times are per segment.** The report's `segments` section (spec/profile.md §3.6) holds the wall time of each program call, and `run.seconds` the runs'. The time of a node or a document inside a program is `null`. It is never estimated.

## 14. Configuration

### 14.1 The `backend` key

`backend` (spec/run-config.md §7.5) chooses between a runtime's steppers. A runtime whose only stepper is a device stepper has nothing to choose: it accepts both `"host"` and `"xla_step"`, and runs its one stepper for either (D295). Its results are compared with other runtimes' at the cross-language tolerance (§15), whichever value the plan carries. A runtime whose only stepper is a host stepper accepts `"host"` and refuses `"xla_step"`.

### 14.2 Run-time options

The device is a run-time option of the runtime's API and command line, like the thread count, never a run-config or plan key (D300). So are the capacities of §3.2, the reference-order configuration where a runtime offers it (§6.3), and the choice between loops and unrolling. All of these can change a result's last bits, and on a CPU device so can the thread count, as the compiler of a plan's documents does (D237).

The runtime's output says which device a result was computed on, and in which configuration where it offers more than one, as it does for a measuring run (spec/operator-interface.md §8.1). In a conformance result file the field `device_stepper` says so (spec/toy-problems.md §3).

## 15. Reproducibility and agreement

| Comparison | Required |
|---|---|
| Two runs of the same compiled program on the same device, with the same thread count and the same inputs | bitwise |
| A run resumed from a restart file and the uninterrupted run, under that same condition (§12) | bitwise |
| Everything else: a device stepper against a host stepper or another runtime; two lane capacities, paddings, batch compositions or lane positions; segments of different lengths, or programs with different record-buffer capacities; a loop and its unrolled form; a replay and the recorded run; two kinds of device; two thread counts | the written tolerances |

- For a device stepper this table replaces every other chapter's requirement of equal bits between two results of a run's arithmetic (spec/tape.md §3, spec/partitioning.md §9.1, spec/toy-problems.md §2.1, for example). A conformance check that compares bits compares a device stepper's results at a tolerance written for it.
- "Bitwise" covers what spec/partitioning.md §9.1 says: states at output times, counts and return codes.
- A runtime MUST use its compiler's deterministic mode where one exists.
- For `replay` and `invariance` where the table permits tolerance, compare every accepted state and the end state for replay, and every output state for invariance. For each scalar component (including its cell index), let $M$ be its largest absolute value over the compared times in either run. Require finite values and $|x-y| \le r M$ at each time, including exact agreement when $M=0$. Unless the check specifies otherwise, use $r=10^{-9}$ for binary64 and $10^{-5}$ for lower precision.
- Output times, unit identities, return codes and any failing node, unit and check must match exactly. Replay must follow the recorded sequence and decisions exactly (§9), with rejected counts taken from the tape. Invariance requires exact accepted and rejected counts per unit unless that unit's adaptive attempt sequence differs (number, time, size or acceptance). For such a difference compare output states with the check's `rtol_steps_differ`, defaulting to $r=10^{-4}$, and report both counts. A changed count alone without evidence of changed attempts does not qualify. Other checks retain their own criteria, including spec/partitioning.md §9.5's truth run.
- The optional configuration of §6.3 adds no requirement.
- A comparison of result files MAY read `device_stepper` (spec/toy-problems.md §3) to choose among the tolerances written for it. Nothing else depends on the field. Equal fields do not promise equal bits, since the field does not hold the thread count, the capacities or the choice between loops and unrolling (§14.2). A configuration name the comparison does not know changes no tolerance.

## 16. Validation

Each construct is checked at every level that applies, from the bottom up:

| Level | Check | Expected |
|---|---|---|
| Fragment | A document's fragment inside a caller's program against its stand-alone program, on the same inputs | the fragment contract's tolerance |
| Kernel primitive | Each stage sum, norm, factorization and solve against the host's, on random inputs | a rounding bound written for the primitive |
| Method | Each method on the toy problems against the host runtimes | the case's tolerance |
| Schedule node | Each combinator and solve on the conformance cases | as for a method |
| Model | The EqWeFiC thunderstorm first, then the EqWeFiC chemistry column (D299) | the tolerances of each model's comparison |
| Determinism | The same program run twice; a run resumed from a restart file | bitwise |
| Invariance | Lane capacities, paddings and batch compositions; small record buffers against large ones; a replay against the recorded run | the written tolerances |
| Injected faults | A subscript out of range, a rejected factorization, a Newton cap, a non-finite state, a full record buffer | §8's recovery, or the host's return code and what §8.2 returns |

Include the following cases.

- With `dt=10` and a root leaf, compare an output stop at 5 with the same tstop without host contact. Check the invocation's history, counts and final state at 10. Inject a fault after 5 and require the state and time at 0 with the output at 5 retained once.
- Run a macro step with many accepted steps and capacity for one step record without history. Check counts and final state against full history with ample capacity, both endpoint checkpoints, and zero step-record transfers, capacity stops or rebuilds.
- For different compiled programs in binary64 with $M=1$, check that a difference of $10^{-8}$ fails replay and same-sequence invariance. It passes invariance with a documented extra adaptive rejection and matching codes, and fails again with a changed code.

Also apply these rules.

- Tests MAY compare the adjoint with automatic differentiation of a replayed program, as an oracle beside those of spec/adjoint.md §7.
- Runs on a CPU device gate changes. Runs on an accelerator are made and recorded once per milestone (D299).

## 17. Known deviations

### 17.1 Rust, `backend: "xla_step"`

As of 2026-12-24 (D202–D206), Rust's lowered stepper differs from this chapter as follows. The Rust runtime adopts the chapter later (D296), and until then these are recorded, not errors.

| Section | What Rust does |
|---|---|
| §3.3 | When a run between two observed times needs several calls (below), a call ends wherever its count of steps does, which may be inside a macro step, not only at a macro-step boundary. |
| §3.1, §3.2 | Forcing is not a program input. The values of data with one epoch and of array parameters are packed into the program as constants when it is built, so changing them needs a new program. Data with several epochs is refused. |
| §8.2, §8.3 | The status word is one number: the index, within the call, of the first entry of the step list (one leaf step, split step or map) that failed, or −1. It carries no return code, node, document, element or time. The state returned with a fault is the failed entry's, not the last completed macro step's, and the driver discards it. After the host replay a failed run returns the host's error, with no state or time. |
| §11 | At every observed time the host downloads the whole state, whatever the outputs ask for. |
| §13 | The profile holds the lowered runs' number, time and macro steps only: no node, document, solve, leaf or subcycle rows, so no counts for them (spec/profile.md §2), and no `segments` section. |

These are choices this chapter permits, not deviations:

- **Host replay.** A call with a fault is replayed on the host stepper from the state it started from, reported and counted (§8.4). The retry without equilibration and the pivoted fallback are taken there rather than in the program.
- **Bitwise agreement with the host.** The lowered step keeps the host's order, and agrees with it bit for bit when contraction is off, which the process sets with the compiler's own flag (`XLA_FLAGS=--xla_cpu_max_isa=AVX`) (§6.3).
- **The result file's `device_stepper`.** Rust's conformance runs use the host stepper and write no such field. A result file written from an `xla_step` run MAY have it, with `configuration` `reference_order` when contraction is off (spec/toy-problems.md §3).
- **A step capacity.** One call takes at most a fixed number of steps (`ESI_XLA_STEP_KMAX`, default 4096), so a long run between two observed times takes several calls (§3.3).
- **Refused constructs.** Adaptive and implicit leaves outside a `split_explicit` node's linearized θ-steps, `solve` nodes, subcycles, `every`, `bind_dt` and frozen operators on a leaf, `cell` and `shard` scope, step limits, switching surfaces, integrands, time-varying forcing, the tape and its history, the adjoint, restart files, precisions other than f64, a document's fault scan, and the `split_explicit` options D203 lists. There is therefore no error norm, lane pool, record buffer or restart to compare with §6.1, §7, §9 and §12.

### 17.2 Julia

The Julia runtime has no device stepper and refuses `"xla_step"`. The device path architecture §7.8 plans for it adopts this chapter when it is built.

## 18. Open questions

None. The questions this chapter's drafts raised are settled in D298, D301 and D302.
