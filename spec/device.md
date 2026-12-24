# Device steppers

**Status:** draft, 2026-12-24 (D292–D300). Normative for any runtime that offers a device stepper (D296). No runtime conforms to it yet: the Python runtime (D292) is planned against it, and Rust's `xla_step` backend predates it and adopts it later (§17 lists where it differs). The Julia runtime has no device stepper. Background: architecture §7.8 and the design note [`../docs/design_whole_step_xla.md`](../docs/design_whole_step_xla.md).

A device stepper runs a plan's schedule as compiled programs on one device, an accelerator or the CPU seen through the same compiler. It computes what the other chapters specify: the methods, controllers, combinators and solves are those of [`methods.md`](methods.md), [`run-config.md`](run-config.md) and [`partitioning.md`](partitioning.md), unchanged. This chapter says when the host and the device meet, what a program takes and returns, how failures are handled without a host stepper, and which arithmetic orders a device may use. Only §6 lets a device stepper depart from another chapter's arithmetic, and it names each departure.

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
| **reference-order configuration** | The configuration for bitwise conformance runs: multiply-add contraction off and reductions in the host's order (§6.1). |

- **One device per run.** Running one plan on several devices is outside this chapter. Lane index tables and forcing are program inputs (§3.1), so that the cell axis can be divided among devices later without changing what a program is.
- **What is covered.** Everything a host stepper runs: every method, combinator and solve, the tape, replay, the discrete adjoint, restart and the profile. Forward sensitivities are outside this chapter.
- **What is refused.** A device stepper that does not implement a construct the plan uses refuses the run before its first step, naming the construct (spec/run-config.md §7.5). It MUST NOT run part of the schedule on the host.

## 2. The host contact rule

The host acts on a run only at stops (D293). At a stop it:

1. reads the status word of the program call that ended there, one per call;
2. downloads the fields an output due there asks for (§11), the record buffers (§9), and the checkpoint contents when a restart file is due (§12);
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

Its outputs are the new state (the same parts), the record buffers with their fill counts, the values §11 names, and the status word.

The number of steps is an input, or follows from the carry. It is never fixed by the compiled program.

### 3.2 What a compiled program may depend on

A compiled program MAY hold as constants what the plan fixes: the schedule, coefficients, tolerances, shapes, storage patterns, elimination orders. Every value that can change during a run or between runs of a loaded plan (state, parameters, array parameters, forcing, times, lane index tables, shard compositions) MUST be an input. So a forcing refresh, a change of parameters (D218) and a re-sharding (spec/partitioning.md §6.2) never recompile.

Shapes are static. Capacities (lanes, record buffers, step data) are fixed when the program is built, and are run-time options of the runtime (§14.2).

### 3.3 When a segment ends

A segment runs until the first of:

1. it reaches its stop;
2. a record buffer is full (§9), or the step data of a fixed-step schedule (§5.1), whose capacity is fixed too, runs out;
3. a fault with no specified recovery (§8.2).

An early end for reason 2 changes no result: the host drains the buffers, supplies the next step data, and calls the program again from the state it returned, and the run is the one a program of larger capacity gives, bit for bit. Such an end falls only on a macro-step boundary, so a program never has to resume inside a nested schedule:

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

A schedule may hold both kinds. For the same step sequence the two ways give the same times bit for bit when contraction is off.

*Open question 1:* whether time arithmetic computed in the program ($t_n + c_i h$, $t_n + h$, the landing test) must be kept free of contraction in the default configuration too. Recommended: yes. A contracted $t_n + c_i h$ is another number than the host's, and landing and forcing selection compare times.

### 5.2 Loops and unrolling

- The loop over the steps of a segment is a device loop, so that the number of steps is never compiled in (§3.1).
- A loop whose length depends on values (step attempts, Newton iterations, line-search trials, `recover` attempts, location iterates) is a device loop bounded by the limit the specification gives it.
- A loop of fixed length (stages, a `split_explicit` node's substeps, pivots, levels) MAY be unrolled or emitted as a device loop. The choice is the runtime's, for compile time and program size. Both forms MUST give the same bits with contraction off.

*Informative.* A compiler that fuses operations may recompute a long dependency chain once per consumer. Rust's backend met this in the θ-step's elimination and cuts it into pieces the compiler does not fuse across (D204, D205). Such grouping changes no operation and no order.

## 6. Arithmetic and reductions

### 6.1 Two configurations

| | Reference-order configuration | Default configuration |
|---|---|---|
| Multiply-add contraction | off | the compiler's choice |
| Norms (§6.2) | sequential, ascending | fixed balanced tree |
| Use | bitwise conformance runs (§15) | every other run |

The configuration is a run-time option. Conformance runs that compare bits MUST use the reference-order configuration.

### 6.2 The error norm

The ratios, squares, sum and square root are those of spec/methods.md §7, in f64. The sum of the squares is taken:

- in the reference-order configuration, sequentially over ascending index, as spec/methods.md §7 and spec/partitioning.md §5 say;
- in the default configuration, as a **fixed balanced tree** over the terms in the same ascending index (architecture §7.8).

This applies to every norm of spec/methods.md §7 that a leaf forms: the error estimate's, the Newton increment's (§5.2 there), the residual estimate's (§3.2 there) and the first step's (§9 there), under every `dt_scope`. The tree's shape MUST depend only on the number of terms $N$ of the norm, never on lane capacity, padding, batch composition or timing. So a norm's value does not depend on how its terms are stored: where a runtime stores them in a longer array, padding and masking add only $+0.0$ terms after the $N$th, and the sum MUST be the one the $N$ terms alone give, bit for bit. The default configuration's tree replaces the sequential order of spec/methods.md §7 and spec/partitioning.md §2.2 and §5 for a device stepper only. A host stepper keeps the sequential order.

*Open question 2:* which balanced tree. Recommended: adjacent pairs, level by level (term $2i$ with term $2i+1$, an odd last term carried up unchanged). The terms are non-negative, so trailing $+0.0$ terms then change nothing, as the shape rule requires.

### 6.3 Contraction

spec/methods.md §3.1 and §7 and spec/partitioning.md §3.1 rule 3 forbid contracting sums into fused multiply-adds. A device stepper meets them in the reference-order configuration. In the default configuration the compiler may contract, so results agree with a host stepper to rounding (§15). The lane rules of §7 hold in both.

### 6.4 Other sums

- Sums over stages, tableau terms and an operator's accumulation keep the order the other chapters give, in both configurations.
- Integer counts, and the minimum or maximum of floating-point values, are exact under any order. A minimum or maximum that must propagate a NaN does so as the rule that uses it says (spec/methods.md §9, for example).
- A reduction inside a document has the order EarthSciAST's fragment contract gives it.

*Open question 3:* whether the default configuration's tree also applies to the solvers' other long sums: the 2-norms of `rel_change` and of the line search's merit, GMRES's dot products (spec/methods.md §15.2, §15.3), and the sums of spec/adjoint.md §6.4. Recommended: yes, with the shape rule of §6.2. The re-sharding signal $R_c$ (spec/partitioning.md §6.2) is a short sum per cell and would keep its stated order.

## 7. Lanes

Leaves under `dt_scope` `cell` and `shard`, and the groups of a grouped subcycle, run as lock-step batches of lanes. The contract is spec/partitioning.md §2.3–§2.4 and §3, unchanged. On a device it means:

- **Per-lane control state.** Each lane keeps its own time, step size, controller state (spec/methods.md §8.6), first-same-as-last value, solver iteration state, counts and return code. For a batch of leaves, one iteration of the batch's loop is one step attempt of every active lane; for groups whose child is made of several nodes it is a node round (spec/partitioning.md §3.5). A lane accepts or rejects by a select on its own values, and success of a factorization or a solve is a value per lane.
- **No arithmetic across lanes.** No reduction runs across lanes, with one exception that no lane's values see: whether any lane is still active, which ends the loop.
- **Inactive lanes.** A lane that has reached its end or failed is frozen: its state and records keep their values whatever the batch goes on to compute. A frozen or padding lane holds finite valid inputs (rule 2 of spec/partitioning.md §3.1). A failed check, a rejection or a count in one is ignored.
- **Invariance.** A lane's result is the result of its cell, shard or group run alone, bit for bit, whatever the lane capacity, the padding, the lanes that share its batch, its position and the order of work. This holds in both configurations of §6.1.
- **Failures.** A lane that fails does not stop the others. The batch runs until every lane has ended, and the invocation's code or error is then the first in canonical order (spec/partitioning.md §2.3). Because checks come back per lane (§4), a failed check fails only its own lane, which is what rule 5 of spec/partitioning.md §3.1 requires, and no call has to be evaluated again lane by lane.
- **Compaction and refill.** A program MAY, between iterations, scatter retired lanes back, move active lanes together and refill free lanes from the shard's queue. It does so on the device, by gathers over index tables. It MAY instead leave retired lanes frozen until the batch ends. Neither choice changes a result.
- **Capacity.** The lane capacity is fixed per compiled program. The plan's `lanes`, when present, is the capacity asked for (spec/partitioning.md §10). Otherwise the runtime chooses.

Under `global` the whole leaf shares one controller and its cells are batched only as data: spec/partitioning.md §2.2 holds, with the norm of §6.2.

*Open question 4:* how a runtime guarantees the invariance to capacity in the default configuration. Programs of different capacities are compiled separately, and a compiler that is free to contract, or to evaluate the last lanes of a batch with other instructions, may round them differently. Candidates are a fixed set of capacities whose equality is tested, and contraction off in lane programs.

## 8. Recovery and faults

### 8.1 Recovery is in the program

In a runtime without a host stepper, every recovery the specification defines is part of the device program (D297):

| Recovery | Where specified |
|---|---|
| Reject and shrink: a non-finite error, a domain violation, a Newton failure ($h/2$), a singular $W$ | spec/methods.md §8.5 |
| The retry with the original matrix after row equilibration | spec/methods.md §4.2 |
| The pivoted fallback of a block reduction whose factors are not accepted, and the dense fallback of a bordered column | spec/operator-interface.md §8.3, spec/methods.md §4.2 |
| The shifted retry of a Newton system | spec/methods.md §15.3 (D235) |
| The `recover` ladder of a `solve` node | spec/methods.md §15.7 |
| Rejected trials and located switches | spec/methods.md §16.6, §18.3, §18.6 |

Each is taken for the lane or block that needs it, under the condition its section gives, and gives the values that section gives. A program MAY compute both the ordinary result and the fallback and select one. A failure, a check or a count in the result that is not selected is then ignored: only what a host stepper would have evaluated can fail a run.

### 8.2 Faults

A **fault** is a failure with no specified recovery left: a return code of spec/methods.md §12 other than `Success`, or a failed fail-closed check of a document. It ends the segment at the last accepted step, with the specification's return code. The host reads the status word, drains the record buffers, and raises the failure as a host stepper does: the same code, naming the node and, under `cell` or `shard`, the unit. A check's failure is an error rather than a code and takes precedence as spec/partitioning.md §2.3 says. The state returned is the one after the last accepted step, never the failed attempt's.

*Open question 5:* what state and time a failed run gives back when a leaf fails inside a macro step whose earlier nodes have already advanced the state. The specification is silent: spec/methods.md §12 says only that the code ends the run, naming the leaf and cell, and a result file (spec/toy-problems.md §3) has no failed form. The host runtimes differ:

- **Julia** returns the run with the code and a message naming the node and its invocation path (`run.retcode`, `run.failure`). `run.u` is the state at the start of the macro step that failed, that is after the last completed one, or after the leading nodes of `step.after` when a later part of the step failed. The outputs and tape records collected before the failure are kept as the run's options say. No time is returned as such; the path gives the macro step index. An error that is not a return code (a failed check) is thrown instead, and `run.u` is not set.
- **Rust** returns an error whose message names the node, the code and the path. It returns no state, time or outputs. Records already streamed to a store stay there.

Recommended: the state and time after the last completed macro step, which is Julia's state without `step.after`, with the time of the failing node's last accepted step in the status word for the message.

### 8.3 The status word

The program returns one status word per call. It MUST tell the host:

- how the segment ended: at its stop, early (§3.3) with a full record buffer or no more step data, or with a fault;
- for a fault, the return code or the kind of check;
- for a fault, what the error names: the schedule node, the document of a failed check, and the cell, shard, group or element where the section that defines the failure names one;
- the macro step index and time the returned state stands at.

The layout is the runtime's own, and the runtime documents it. No other runtime reads it.

### 8.4 Replay on a host stepper

A runtime that also has a host stepper MAY handle a condition its program does not by replaying the call on the host stepper (D202): it discards the call's result, takes the state the call started from, runs the same steps on the host stepper, and uploads the state they reach. The result, or the error, is then the host stepper's. The runtime MUST report and count every replay, since the results of those steps have the host's rounding. A runtime without a host stepper has no such alternative, and §8.1 holds.

## 9. The tape and replay

- **Record buffers.** A segment writes what spec/tape.md §2 records into record buffers of fixed capacity: accepted steps, counts, return codes, per-cell and per-shard records, converged unknowns, active sets, `recover` actions, clip and map masks, switching modes, macro-step sizes and reasons. The checkpoints of a run that keeps its history (spec/tape.md §4) are records too. The host drains the buffers at the end of the segment and writes the tape's paths and order (spec/tape.md §1). The form in the buffers is the runtime's own.
- **A full buffer** ends the segment early, at a macro-step boundary, by the rules of §3.3. No record is lost or overwritten, and the run goes on after the drain.
- **Rejected steps** leave only their count, as on a host.
- **Replay** (spec/tape.md §3) is the same schedule with the step sequence as an input in place of the controller. In one configuration on one device it reproduces every accepted state bit for bit.

## 10. The adjoint

The discrete adjoint is spec/adjoint.md's, over the frozen tape. A device stepper runs the reverse sweep as device programs too, one call per reversed segment, under the rules of this chapter: the host contact rule, documents as fragments, recorded steps and decisions as inputs, sums in the orders of spec/adjoint.md §6.4 (open question 3 for the default configuration). Its vector–Jacobian products and second-order products are the plan's derivative documents and the per-method steps of spec/adjoint.md §4 and §5, never automatic differentiation of the forward program (§4). The transposed solves use the factors the method's section names.

## 11. Output, integrands and observed values

- At an output time the host downloads only the fields the outputs due there ask for (spec/run-config.md §7.3), and nothing when none is due. A run that reports its whole state downloads its whole state.
- Observed values an output or a driver asks for are evaluated on the device, from the observed document (spec/operator-interface.md §8.5), at the state of the stop.
- Integrands and `output.accumulators` are integrated states (D26) and live in the carry like any other.
- Writing a store is the host's work, and MUST NOT change what the device computes.

## 12. Restart

A restart time is a stop at a macro-step boundary. The host downloads the checkpoint contents of spec/tape.md §4 there and writes the file of spec/tape.md §6. A run resumed from it is the rest of the uninterrupted run bit for bit, under the conditions of spec/run-config.md §7.3 and on the same kind of device, in the same configuration (§6.1).

A restart file is read by the implementation that wrote it (spec/tape.md §6), a device runtime's included. Beside the fields of spec/tape.md §6, a device runtime's file records the kind of device and the configuration of §6.1. Resuming on another kind of device or in another configuration is refused (`restart_run_mismatch`), as spec/tape.md §6 refuses a file written under another `compiler`: the resumed run would not be the rest of the uninterrupted one bit for bit.

## 13. The profile

A device stepper reports the run profile of [`profile.md`](profile.md):

- **Counts are exact.** Steps, rejections, Jacobians, factorizations, iterations, trials and substeps are counted in the carry, and mean what spec/profile.md §3 says. The work of padding and frozen lanes, and of results that are not selected (§8.1), is not counted.
- **Times** are measured where the host can see them, per segment. `run.seconds` is the runs' wall time. The time of a node or a document inside a program is `null` where the runtime cannot measure it. It is never estimated.

*Open question 6:* the profile's format has no place for times per segment, and does not say how the `evaluations` and `served` counts of documents (spec/profile.md §3.5) treat a masked batch. Recommended: add a `segments` section, and count in `served` the active lanes only.

## 14. Configuration

### 14.1 The `backend` key

`backend` (spec/run-config.md §7.5) chooses between a runtime's steppers. A runtime whose only stepper is a device stepper has nothing to choose: it accepts both `"host"` and `"xla_step"`, and runs its one stepper for either (D295). Its results are compared with other runtimes' at the cross-language tolerance (§15), whichever value the plan carries. A runtime whose only stepper is a host stepper accepts `"host"` and refuses `"xla_step"`.

### 14.2 Run-time options

The device is a run-time option of the runtime's API and command line, like the thread count, never a run-config or plan key (D300). So are the capacities of §3.2, the configuration of §6.1, and the choice between loops and unrolling. Unlike the thread count, the device and the configuration can change a result's last bits, as the compiler of a plan's documents does (D237).

The runtime's output says which device and which configuration a result was computed with, as it does for a measuring run (spec/operator-interface.md §8.1).

## 15. Reproducibility and agreement

| Comparison | Required | Configuration |
|---|---|---|
| Two runs of one program on one device with the same inputs | bitwise | both |
| Lane capacity, padding, batch composition, lane position, compaction | bitwise | both |
| Where record buffers or step data cut the run into segments | bitwise | both |
| A stage loop unrolled or as a device loop | bitwise | contraction off |
| A device stepper and a host stepper | bitwise expected where the specification fixes the order of the arithmetic | reference-order |
| A device stepper and any other runtime | the tolerance written in the case (`cross_language`, spec/toy-problems.md §2.1) | default |

- "Bitwise" covers what spec/partitioning.md §9.1 says: states at output times, counts and return codes.
- A runtime MUST use its compiler's deterministic mode where one exists.
- In the reference-order configuration, a difference from a host stepper is investigated, not absorbed by a tolerance. Two causes are known and do not count against a runtime: elementary functions (`exp`, `pow` and so on), whose rounding no chapter fixes, and a device compiler that flushes subnormal numbers to zero (D205).
- In the default configuration a rounding difference in an error estimate can change an accept or reject decision, and every later step. Such cases are compared as step sequences that differ (`rtol_steps_differ`, spec/partitioning.md §9.5).
- Results on two kinds of device agree to tolerance only.

## 16. Validation

Each construct is checked at every level that applies, from the bottom up:

| Level | Check | Expected |
|---|---|---|
| Fragment | A document's fragment inside a caller's program against its stand-alone program, on the same inputs | bitwise, contraction off |
| Kernel primitive | Each stage sum, norm, factorization and solve against the host's, on random inputs | bitwise in the reference-order configuration |
| Method | Each method on the toy problems against the host runtimes | bitwise in the reference-order configuration where §15 expects it; the case's tolerance otherwise |
| Schedule node | Each combinator and solve on the conformance cases | as for a method |
| Model | The EqWeFiC thunderstorm first, then the EqWeFiC chemistry column (D299) | the tolerances of each model's comparison |
| Determinism | Two runs; lane capacities, paddings and batch compositions; small record buffers against large ones | bitwise |
| Injected faults | A subscript out of range, a rejected factorization, a Newton cap, a non-finite state, a full record buffer | §8's recovery, or the host's return code |

- Tests MAY compare the adjoint with automatic differentiation of a replayed program, as an oracle beside those of spec/adjoint.md §7.
- Runs on a CPU device gate changes. Runs on an accelerator are made and recorded once per milestone (D299).

## 17. Known deviations

### 17.1 Rust, `backend: "xla_step"`

As of 2026-12-24 (D202–D206), Rust's lowered stepper differs from this chapter as follows. The Rust runtime adopts the chapter later (D296), and until then these are recorded, not errors.

| Section | What Rust does |
|---|---|
| §3.3 | When a run between two observed times needs several calls (below), a call ends wherever its count of steps does, which may be inside a macro step, not only at a macro-step boundary. |
| §3.1, §3.2 | Forcing is not a program input. The values of data with one epoch and of array parameters are packed into the program as constants when it is built, so changing them needs a new program. Data with several epochs is refused. |
| §8.2, §8.3 | The status word is one number: the index, within the call, of the first entry of the step list (one leaf step, split step or map) that failed, or −1. It carries no return code, node, document or element. The state returned with a fault is the failed entry's, not the last accepted one, and the driver discards it. |
| §11 | At every observed time the host downloads the whole state, whatever the outputs ask for. |
| §13 | The profile holds the lowered runs' number, time and macro steps only: no node, document, solve, leaf or subcycle rows, so no counts for them (spec/profile.md §2). |
| §6.1, §14.2 | The reference-order configuration is no option of the runtime. Contraction is on unless the process sets the compiler's own flag (`XLA_FLAGS=--xla_cpu_max_isa=AVX`), and the lowered step agrees with the host bit for bit only then. |

These are choices this chapter permits, not deviations:

- **Host replay.** A call with a fault is replayed on the host stepper from the state it started from, reported and counted (§8.4). The retry without equilibration and the pivoted fallback are taken there rather than in the program.
- **A step capacity.** One call takes at most a fixed number of steps (`ESI_XLA_STEP_KMAX`, default 4096), so a long run between two observed times takes several calls (§3.3).
- **Refused constructs.** Adaptive and implicit leaves outside a `split_explicit` node's linearized θ-steps, `solve` nodes, subcycles, `every`, `bind_dt` and frozen operators on a leaf, `cell` and `shard` scope, step limits, switching surfaces, integrands, time-varying forcing, the tape and its history, the adjoint, restart files, precisions other than f64, a document's fault scan, and the `split_explicit` options D203 lists. There is therefore no error norm, lane pool, record buffer or restart to compare with §6.2, §7, §9 and §12.

### 17.2 Julia

The Julia runtime has no device stepper and refuses `"xla_step"`. The device path architecture §7.8 plans for it adopts this chapter when it is built.

## 18. Open questions

Each is stated, with a recommendation or candidates, where it arises:

1. Contraction of time arithmetic in the default configuration (§5.1).
2. The shape of the balanced tree (§6.2).
3. The order of long sums other than the leaf's norms (§6.4).
4. Guaranteeing lane invariance to capacity in the default configuration (§7).
5. The state and time a failed run gives back (§8.2).
6. Segment times and masked batches in the profile (§13).
