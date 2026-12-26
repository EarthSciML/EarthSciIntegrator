# Lane-batched execution of independent cells

Status: design, December 2026, with the user's decisions of 2026-12-13 (§1.1). Stage 0 and stage 1 are implemented (D231); stage 3's first part, lock-step batches of adaptive Rosenbrock leaves under grouped subcycles on the host, is implemented (D232, §13). Measurements were taken with a standalone benchmark against the derived documents of the EqWeFiC single-column MOSAIC plan used for the step-364 profile.

## 1. Summary

A profile of one WRF-Chem-rule step of the EqWeFiC MOSAIC column found about 80% of integration time inside EarthSciAST's tape, reached through cell programs that evaluate one cell per call. The per-cell solvers that cause this (one KPP Rosenbrock integration per level, one ASTEM sub-cycle per level, MESA relaxation per level and bin) are independent across cells by construction: the planner has already certified that they do not couple.

This document proposes running such independent units as **lanes of one batch**: one lane program call evaluates the right-hand side, Jacobian or observed of many cells, while each lane keeps its own time, step size, controller state, accept or reject decision, Newton iteration and regime. It is general: it applies to any schedule construct whose units the planner certifies as independent, and has no MOSAIC-specific path.

The main findings:

- **The specification already describes this model.** spec/partitioning.md §3 (lane pools: per-lane step size, compaction, padding with no scalar tail, lane-exact kernels, lane-by-lane re-evaluation of a failed call) is exactly the lock-step lane model, written for `dt_scope: cell`. What is missing is (a) applying it to the units the profile hits (the groups of grouped subcycles and the blocks of relax and Newton solves, whose operators may be column-class or use `cell_block` storage), and (b) a lock-step implementation; today's lane pool runs one operating-system thread per lane and meets at a `Batcher` for each evaluation.
- **The EarthSciAST API needed already exists.** Lane programs over columns (`LaneKind::Columns`, what `cell_program` uses), per-lane times (`eval_times_into`, U19) and pre-gathered inputs are in earthsci-ast 0.20.1. No new evaluator is needed; one small, optional addition is proposed (§10).
- **Measured (§2):** gas chemistry is overhead bound: from one cell per call (as the runtime calls it today) to 59, its right-hand side falls from 92.5 to 0.96–3.2 µs per cell and its Jacobian from 614 to 9–17 µs. The ASTEM and MESA documents are not: they cost 37–356 µs per cell (0.6–9 ms for their Jacobians) even over the whole domain, so batching gains them at most 1.9 times. For the profiled single-column step, batching alone would save about 10–15%; the larger lever there is the per-cell cost of the MESA and ASTEM documents, a separate question (§14); per-document XLA evaluates the MESA documents 5.8 times and the ASTEM right-hand side 2.8 times faster than the native tape, which points at the tape's handling of those documents. Batching pays most where documents are cheap and calls are many: gas chemistry, observeds and maps, 3-D runs and tolerance-mode trials.
- **Recommended first step, independent of batching:** stop copying the whole model state on every cell call (39 µs to 11.6 ms per call, §2.2).
- **Recommended first batching stage:** batch the groups of a grouped subcycle (gas chemistry per level) through the existing `Batcher`, generalised from cell lane programs to column lane programs with per-lane state sources. The existing scalar controllers run unchanged on each lane, so results stay bit for bit identical by construction.

### 1.1 Decisions (2026-12-13)

- **Tier A first.** Stage 1 runs today's scalar per-unit code on lane threads, with only the evaluations pooled through the `Batcher`; results are bit for bit identical by construction (spec/partitioning.md §3.1 rules 1–5). Lock-step lane kernels (tier B) come later, as stage 3.
- **D208's rejection is reversed, for evaluations only.** D208's threads and its merge in group order stay; what changes is that the groups' evaluations at their cells may share one lane-program call (D231).
- **Automatic wherever the planner certifies it, with a run-time switch** (`RunSpec::set_lanes`, `run_plan --lanes <n>`) to turn it off (`1`) or set the batch size. Never a run-config or plan key (D99). *As implemented (D231) the default is off for now*: on the MOSAIC column, tier A was bit for bit identical but made the served step 1.5 times slower on one thread and 1.7 times on 16 (thread hand-offs at every evaluation and stalls behind each lane's own work; §14 risk 2). Turning it on by default waits for tier B. *With stage 3's lock-step batches (D232) the default is 64 lanes*: lock-step batches serve the grouped subcycles they are certified for when a batch would hold at least 8 groups, bit for bit as before and no slower on the column; pooled batches run only when asked for (`set_pooled_lanes`, `run_plan --pooled-lanes`).
- **Results never depend on batch size or composition, on any device.** This answers question 5 of §14: on a device too, lane capacity, padding and which lanes share a call must not change a value.
- **A fixed capacity ladder of 8 and 64 for now.** Choosing capacities per document from a calibration at load is future work. As implemented, the requests of one document fill calls of 64, then of 8, and the rest go one lane per call, never padded: on the column, padding calls of the ASTEM and MESA documents (milliseconds per cell) to 64 lanes cost more than batching saved. *Replaced:* the sizes are one run-time setting, by default the powers of two up to 128, and what a full call leaves over is padded into one call where that is cheaper than more, smaller calls.
- **The device path follows the whole-step XLA design** ([`design_whole_step_xla.md`](design_whole_step_xla.md), cited by D202 and xla_step.rs; the normative text is now [`../spec/device.md`](../spec/device.md)) and its milestones: M0 the EarthSciAST fragment API, M1 the driver and fixed-step explicit leaves, M2 `split_explicit`, M3 linearly implicit solves (batched block LU, `BlockReduction`, `Banded`), M4 Newton, Picard and PTC loops and global adaptive control, M5 per-cell lane pools, `subcycle` and `every`, and switching surfaces. Architecture.md's M5g is the Julia GPU gate (lane pools at fixed capacity, bitwise run to run on one device). §6 and §13 place the stages against them.
- **The per-cell cost of the ASTEM and MESA documents in EarthSciAST's native tape is investigated separately**, in parallel with this work (question 1 of §14).

## 2. Measurements

### 2.1 Method

A standalone benchmark builds each derived document of the profiled plan with EarthSciAST 0.20.1's native compiler, exactly as the runtime does (`esm_problem` with `Compiler::Native`, then `rhs_program`), and times three ways of evaluating `n` cells per call:

- **Cell program**: `cell_program(sets, n)` and `eval_cells_into` with `n` cells: what the runtime calls today (at `n = 1` inside a group, `n ≤ 16` in relax). The runtime adds a copy of the whole canonical state on every call (`eval_cells_with`, numeric.rs:850); that copy is timed separately and shown as "+copy".
- **Lane program**: `lanes(LaneKind::Columns { sets }, n)` and `eval_into` on lane-layout buffers, so without the whole-domain gather and scatter; also with **pre-gathered inputs** (`gather_lane_inputs` once, then `eval_gathered_into`) and with **a different time per lane** (`eval_times_into`).
- **Whole domain**: `eval_into` over the column, for reference.

Sizes 1, 8, 59 and 512 cells per call; 512 replicates the column's cells (a cell listed twice is evaluated twice). Cell sets: `lev` for gas chemistry and ASTEM, `lev, bin` for MESA (472 cells in the domain). Each figure is the median of seven repetitions of about 0.15 s, on one core of an exclusive node (Intel Xeon Gold 6248, 2.5 GHz; the profile used a Xeon 6741P, so absolute times differ slightly). The Jacobian is the plan's Jacobian document, which is what the runtime evaluates (`PlannedOperator::jac`, `assemble`), before its band points are scattered into the matrix; observed evaluation is represented by ASTEM's held-values document (`astem.held`) and MESA's frozen-residual document.

### 2.2 Results

Microseconds per cell. "Cell" is the cell program, "+copy" adds the runtime's whole-state copy spread over the call's cells, "lane" is the lane program, "gathered" the lane program with pre-gathered inputs.

| Document | cells per call | cell | cell +copy | lane | gathered | whole domain |
|---|---:|---:|---:|---:|---:|---:|
| gas chemistry right-hand side | 1 | 53.1 | 92.5 | 49.6 | 25.3 | 0.79 |
| | 8 | 8.1 | 13.0 | 6.8 | 3.6 | |
| | 59 | 3.2 | 3.9 | 1.7 | 0.96 | |
| | 512 | 2.8 | 2.9 | 1.1 | 0.89 | |
| gas chemistry Jacobian | 1 | 490 | 614 | 456 | 380 | 8.1 |
| | 8 | 71 | 86 | 60 | 50 | |
| | 59 | 17.3 | 19.4 | 10.8 | 9.0 | |
| | 512 | 10.9 | 11.1 | 4.4 | 3.7 | |
| ASTEM held values (observeds) | 1 | 7.1 | 46.5 | 5.5 | 4.6 | 0.16 |
| | 8 | 1.9 | 6.9 | 0.83 | 0.70 | |
| | 59 | 1.6 | 2.2 | 0.31 | 0.26 | |
| | 512 | 2.2 | 2.2 | 0.53 | 0.52 | |
| ASTEM right-hand side | 1 | 537 | 576 | 527 | 694 | 356 |
| | 8 | 364 | 369 | 360 | 360 | |
| | 59 | 357 | 358 | 354 | 355 | |
| | 512 | 389 | 389 | 385 | 385 | |
| ASTEM Jacobian | 1 | 12,573 | 24,218 | 10,164 | 10,131 | 9,059 |
| | 8 | 10,249 | 11,704 | 8,736 | 8,745 | |
| | 59 | 10,403 | 10,601 | 8,862 | 8,874 | |
| MESA residual (per level and bin) | 1 | 71 | 110 | 71 | 68 | 37.6 |
| | 8 | 45 | 50 | 45 | 44 | |
| | 59 | 38 | 39 | 37 | 37 | |
| | 512 | 40 | 40 | 39 | 39 | |
| MESA frozen residual | 1 | 94 | 189 | 92 | 89 | 41.5 |
| | 8 | 52 | 64 | 51 | 50 | |
| | 59 | 53 | 55 | 41 | 40 | |
| | 512 | 44 | 45 | 43 | 43 | |
| MESA Jacobian | 1 | 947 | 1,428 | 931 | 921 | 572 |
| | 8 | 621 | 681 | 614 | 610 | |
| | 59 | 570 | 578 | 558 | 714 | |

The runtime's whole-state copy is 39 µs per call for the gas chemistry and ASTEM right-hand-side layouts (25,252 values), 124 µs for the gas-chemistry Jacobian layout, 95 µs for the frozen residual, 481 µs for the MESA Jacobian and 11.6 ms for the ASTEM Jacobian (5.6 million values). Per-lane times cost nothing measurable: no document refused lanes at different times. 

**Per-document XLA.** EarthSciAST's `xla` compiler serves only whole-domain programs (`rhs_program_compiled`; lane and cell programs of it are refused), so it was timed over the whole column only (59 levels, or 472 level-and-bin cells for MESA), in a separate job (native figures from the same job beside it). It built with the feature `xla`, the prebuilt `xla_extension` 0.10.0 already on scratch, and AOCC's libclang for the bindings; compile took 0.1–5.9 s per document.

| Document (whole domain) | native µs per cell | XLA µs per cell | agreement with native |
|---|---:|---:|---|
| gas chemistry right-hand side | 0.80 | 4.63 | 6.5e-11 relative |
| gas chemistry Jacobian | 8.7 | 8.8 | 4.6e-14 |
| ASTEM held values | 0.16 | 0.31 | bitwise |
| MESA residual | 40.8 | 7.1 | 3.2e-13 |
| MESA frozen residual | 45.2 | 7.7 | 2.9e-13 |
| ASTEM right-hand side | 378 | 133 | some elements differ where native gives zero; not checked further |

So XLA is slower than the native tape for the cheap gas-chemistry and held-value documents, equal for the gas-chemistry Jacobian, and **5.8 times faster for MESA and 2.8 times faster for the ASTEM right-hand side**.

### 2.3 What the numbers say

1. **The hypothesis holds for gas chemistry and small observed documents.** From one cell to 59 cells per call the gas-chemistry right-hand side falls from 92.5 µs per cell (as the runtime calls it) to 3.2 µs through a cell program and 0.96 µs through a lane program with pre-gathered inputs: 29 to 96 times cheaper. The Jacobian falls from 614 µs to 17 µs (cell program) or 9.0 µs (lane, gathered): 35 to 68 times. ASTEM's held values fall from 46 µs to 0.26–1.6 µs. At 59 lanes the lane program reaches the whole-domain program's cost per cell (0.96 against 0.79 µs), so most of the remaining cost is real arithmetic, within a factor of 2–5 of WRF's compiled KPP right-hand side (0.2–0.5 µs). The Jacobian stays 10–20 times WRF's `Jac_SP` (0.4 µs): its document writes 1,354 values per cell.
2. **It does not hold for ASTEM and MESA.** Their documents cost 37 µs (MESA residual, per level and bin), 41 µs (frozen residual), 356 µs (ASTEM right-hand side, per level), 0.57 ms (MESA Jacobian) and 9 ms (ASTEM Jacobian) per cell **even in the whole-domain program**. Batching gains at most 1.9 times (MESA residual 71 to 38 µs), and nothing for the ASTEM right-hand side and Jacobian. A profile of the ASTEM right-hand side at 59 cells shows the time in straight-line and fused tape kernels, not in per-call setup: the per-cell work itself is large. Yet XLA evaluates the same MESA documents 5.8 times faster and the ASTEM right-hand side 2.8 times faster over the whole domain: much of their per-cell cost is how the native tape executes these particular documents, not arithmetic they must do.
3. **Saturation is near 59 lanes.** From 59 to 512 replicated cells the gas-chemistry costs fall a further 8–60% only for the lane program; the cell program's gather and scatter (about 1.5–2 µs per cell for the right-hand side) then dominate, and some documents get slower at 512 (cache). Capacities of 32–64 are the useful range on this CPU; 8 lanes recover about 75% of the per-call saving for gas chemistry.
4. **The cell program's own gather and scatter matter once batched.** At 59 cells the gas-chemistry right-hand side costs 3.2 µs through `eval_cells_into` against 0.96 µs through the lane program with pre-gathered inputs. The batched path should therefore keep lane-layout state and pre-gathered inputs per batch (the lane pool's way, lanes.rs), not go through whole-domain gather and scatter on every call.
5. **The runtime's whole-state copy is a separate, cheaper fix.** At one cell per call it adds 39 µs to a 53 µs right-hand side, 124 µs to the Jacobian, and 11.6 ms to an ASTEM Jacobian call. Copying only what the program reads (`read_map`), or only the listed cells' columns, removes most of it without any batching.

### 2.4 What this means for the profiled step

The profiled step (one thread, about 2.85 s) spends 1.77 s in the ASTEM sub-cycles (1.21 s of it in `mesa_phase`), 0.61 s in `mesa_entry` and `mesa_solve`, and 0.19 s in gas chemistry. Gas chemistry would fall to about 0.02–0.04 s with batching (277 accepted steps, each about three right-hand sides and one Jacobian per level, at 12–27 µs per cell-step batched against 690–890 µs today; plus the dense 64×64 LU per level, which batching does not change in the first stage). The MESA passes are already compacted (8 bins per level per call, D190), most levels stop after one pass while two run all 80, and the documents' cost is intrinsic, so batching saves perhaps 10–20% of `mesa_phase`. **For this single column, batching alone would cut the step by roughly 10–15%; removing the whole-state copies adds a few percent more.** The dominant lever for this case is the per-cell cost of the MESA and ASTEM documents (37–356 µs per cell, against microseconds in WRF), which is a question about those documents and their lowering, outside this design (§14, question 1). Batching is the right lever for overhead-bound documents (gas chemistry, observed and held values, maps, small leaves), which dominate in 3-D runs where every column repeats them and in tolerance mode where trials multiply the calls.

## 3. What already exists

Paths are relative to `rust/` in the EarthSciIntegrator repository unless they name EarthSciAST (earthsci-ast 0.20.1 in the cargo registry, `src/simulate_array/range/`). "Reuse" means use as is; "extend" says exactly what changes; "new" means nothing equivalent exists.

### 3.1 Evaluating documents over many cells

| Piece | Where | What it does | Verdict |
|---|---|---|---|
| Lane program | EarthSciAST `RhsProgram::lanes` (mod.rs:1367), `LaneProgram` (lanes.rs:76) | Rules rewritten over a lane axis of fixed capacity; lane index fastest in every block; `Cells` (one lane per cell, every state over the cell sets) or `Columns` (one lane per cell of the cell sets, every other axis whole in the lane) | Reuse |
| Per-lane time (U19) | EarthSciAST `eval_times_into` (lanes.rs:379) | One call, one time per lane; refuses (`MixedTimes`) only when a state-free observed of `t` has no per-lane form | Reuse |
| Pre-gathered inputs | EarthSciAST `lane_inputs`, `gather_lane_inputs`, `eval_gathered_into`, `eval_gathered_times_into` (lanes.rs:396–515) | Gathers cell-only non-state reads (coordinates, array parameters, forcing) once per cell list, then skips it on every call; ReSEACT's largest single win (§4) | Reuse |
| Cell program | EarthSciAST `cell_program` (cells.rs:119), `eval_cells_into` (cells.rs:205) | A `Columns` lane program plus gather from and scatter to the whole-domain layout; padding repeats lane 1; bit for bit the whole-domain value | Reuse; its gather takes every lane from one whole-domain `u` (see §10) |
| Planner wrapper | earthsci-integrator-planner/src/numeric.rs:775 (`Program::cell_program`), :822–863 (`eval_cells_with`, `eval_cells_with_extra`) | Builds the cell program; every call first copies the **whole canonical state** into the program layout (loop over `map`, numeric.rs:850, not `read_map`) | Extend: copy only `read_map`, or only the listed cells' columns |
| Scoped evaluation | earthsci-integrator/src/planned.rs:602–640 (`ScopeCells`, `CellScope`), :1031–1072 (`scope_cells`, `eval_scoped`), `SCOPE_CELL_CAPACITY = 1` (:610) | Inside a grouped subcycle or solve team every document evaluates only at the scope's cells, at capacity 1 | Extend: route to a batch (§7) |
| Relax at cells | planned.rs:4072–4330 (`RELAX_CELL_CAPACITY = 16`, `DocCells`, `PlannedRelaxCells`) | Relax passes evaluate residual and frozen documents only at unstopped blocks' cells (D190) | Reuse; it is already compaction by cell list |
| Lane operators | earthsci-integrator/src/lanes.rs:38–229 (`LaneDoc`, `LaneOps`) | A leaf's right-hand side, Jacobian and time-derivative lane programs with maps from a unit's state; **`Cells` kind only**, per-cell blocks only (lanes.rs:94–99) | Extend: a `Columns` variant whose lane inputs come from a per-lane state view |
| Batcher | lanes.rs:820–963 | Lanes are threads; each posts an evaluation request; when all active lanes have posted, requests are grouped by operator, document, forcing epoch and parameter bits and served by `eval_times_into` in chunks of capacity; a failed chunk is re-run lane by lane (:741–753); `leave` retires a lane | Extend: accept requests from groups and solve blocks, not only `dt_scope` units |
| Whole-domain operator calls | planned.rs:2196 (`rhs`), :2325 (`jac`) | Loop over every written field and every band point of the whole domain on every call, even inside a scope; leaf buffers are model-sized (leaf.rs:927–965) | Extend: restrict to the unit's rows (already done for `jac_over` with `leaf_points`) |

### 3.2 Per-cell step control

| Piece | Where | What it does | Verdict |
|---|---|---|---|
| `dt_scope: cell` / `shard` | earthsci-integrator/src/scope.rs:687–1000 (`invoke_sampled`) | Units are cells or shards; a `LeafPersist` per unit; executors take units from an atomic counter; under `cell` with capacity > 1 each executor runs `capacity` lane threads sharing one `Batcher` (:741–866) | Reuse the pattern; it is today the only per-lane-controller path |
| Spec of the pool | spec/partitioning.md §2.3, §3.1–§3.4 | Per-cell controller, first step, norm, return code; rules 1–5 for bit identity; pool step with compaction and refill; per-lane `W` | Reuse; it becomes the contract for every batched construct |
| Controllers | earthsci-integrator-solvers/src/controller.rs:10–36, :235, :295; rosenbrock.rs:278–320; erk.rs:181; implicit.rs:411–439 | One state vector, one scalar step size, one error norm, one decision | Reuse unchanged in the first stages; a lane-vector form is new (§8.1) |
| KPP controller rule | leaf.rs:2057–2070 | Restart from `dt0` with reset controller state on every invocation (D222) | Reuse; per-lane by construction |

### 3.3 Groups, threads and subcycles

| Piece | Where | What it does | Verdict |
|---|---|---|---|
| Grouped subcycle | schedule.rs:108–136 (`GroupRun`), :765–797, :1398–1411 (a child per group), :4320–4339 (`run_group`) | One child (leaves, solves, maps) and one controller per group, inside a `CellScope` of the group's cells | Extend: run groups as lanes (§7) |
| Group controllers | schedule.rs:3693 (`group_limited`), :3729 (`group_doubling`), :4146 (`locate_regime`) | Rule mode (`limits`) and step doubling (`tolerance`), with holds, location and D215/D223/D303 rules; `group_doubling` copies the whole model state per trial (:3794) | Reuse unchanged on each lane (stage 1); extend to copy only the group's DOFs |
| Groups on threads | schedule.rs:4352–4480 (`groups_parallel`), dispatch :5085–5124 | D208: each group on a thread with its own model copy, merged in group order; costliest first (D216) | Reuse; batches become the unit handed to threads (§12) |
| Thread count | schedule.rs:5881–5893 (`set_threads`) | Sets group threads and scoped-leaf executors | Reuse |

### 3.4 Linear algebra

| Piece | Where | What it does | Verdict |
|---|---|---|---|
| Block storage | earthsci-integrator-solvers/src/linalg.rs:51–71, :557–720 | `block_diagonal` lane-innermost `(i·n+j)·ncells + c`; `cell_block` (dense column-major blocks, mixed shapes) | Reuse |
| Batched block LU | linalg.rs:1322–1760 (`BlockLu`) | Factors and solves all lanes per operation, per-lane pivots and row scales; **a zero pivot in any lane fails the whole batch** (:1418) | Extend: per-lane success flags |
| Sparse block LU | sparse_block.rs:56–349 | Shared pattern, lane-innermost data, uniform lanes sized by the whole state (commit 200868b5) | Extend: per-lane success flags |
| Block reduction | reduction.rs:44–57, :307–430 | Symbolic elimination shared by all lanes; stability tracked per lane, one verdict for the batch | Extend: per-lane verdict; the rejected lanes retry with pivoted LU |
| Algebraic linear solve | earthsci-integrator/src/algebraic.rs:1403–1425 | Dense LU block by block; one singular block fails the solve | Extend: use `BlockLu` across blocks when the blocks have one shape |

### 3.5 Solves, events, masks

| Piece | Where | Verdict |
|---|---|---|
| Newton `attempt` | algebraic.rs:1651–1985: one convergence test over all unknowns; `step_scope: block` per-block trust radius and line search (:1717–1945); `newton.chord` (:1732–1792) | Reuse; per-block convergence would change numerics (D217) and is not proposed except where the plan already declares independent groups |
| Solve team | algebraic.rs:1110–1170, :2447–2497: residual and Jacobian on threads, a new thread scope per evaluation, whole-model buffer per part | Extend: batch the parts instead of spawning |
| Relax active blocks | algebraic.rs:2043–2124, `g_at_cells` :1219–1238; `last_pass` :2052–2076, :2340–2399 | Reuse |
| Holds | forcing.rs:75–205 (`TrialHoldScope`, `HoldMasks`) | Extend: a hold scope per lane |
| Jacobian reuse | leaf.rs:185–230 (`JacReuseScope`) | Extend: per lane |
| Switching leaf | switching.rs (whole-leaf location) | Not batched (§8.6) |
| Root finding | earthsci-integrator/src/locate.rs, schedule.rs:4146 | Reuse on each lane |
| Masks | XLA DOF masks (xla_step.rs:1602–1700, xla_split.rs:958), relax `stopped` list, Batcher `active` count | No per-lane activity mask exists in any controller; new in tier B |

### 3.6 XLA

| Piece | Where | What it does | Verdict |
|---|---|---|---|
| Whole-step backend | earthsci-integrator/src/xla_step.rs:1–104, `StepExec` :146–176, `plan_steps` :881, `StepProgram::build` :1751 | One kernel written once against a small trait and executed on the host and in XLA; step times computed on the host; one fault flag per call; host replay on fault | Reuse the pattern for tier B |
| Lane-vector θ-step | xla_split.rs:92–108 (lanes = cells of a block-diagonal leaf), :1164–1180 (reduction slots `[entries, lanes]`), :1510 (`bad` OR across lanes), one-trip `while` loops of about 32 work units (D204, D205) | Straight-line lane-vector elimination in the host's order | Reuse for batched linear algebra on device |
| Per-document XLA | EarthSciAST `rhs_program_compiled(.., Compiler::Xla)` (mod.rs:718–748) | Whole-domain `eval_into` only; lane and cell programs of it are refused | Not usable for batches today (§10) |

## 4. Lessons from the ReSEACT prototype

ReSEACT (the `reseact.esm` model repository; the other working copies found beside it were earlier states of the same code with nothing extra, and a separate Julia environment) is a 3-D chemical transport model, about 85,000 states, SuperFast chemistry, Rosenbrock23 with a symbolic block Jacobian per cell, compiled through Reactant and XLA. What it measured bears directly on this design.

1. **Its production compiled path used one shared step size.** `adaptive_solve` (tools/reactant_handoff/rx_traced_integrator.jl:467–519) is a traced `while` with scalar `t` and `dt` and one root-mean-square error over all states; sharding only splits the sum (tools/shard_chem.jl:331–352). The batched layout (species-major, every block entry a vector over cells) and the pivot-free elementwise block solve (rx_traced_integrator.jl:105–135) are what EarthSciIntegrator's `BlockLu` already took over (D32).
2. **Every per-cell control scheme on XLA lost to the per-call floor.** Capacity builds (tools/capacity_chem.jl), equal-substep dyadic levels (0.021 times the speed: a level must resolve each cell's worst instant, not its integral demand; tools/subcycle_chem.jl:38–74) and per-bucket controllers (0.66 times; tools/bucket_chem.jl:4–41) all lost, mainly to a per-call floor of about 3 ms on XLA:CPU and to a 1.4–2.1 times higher cost per lane at small capacities. The native CPU tape has no such floor (architecture.md §7.6), which is why the native lane pool won: under EarthSciIntegrator, `dt_scope: shard` with 32 shards of 205 lanes ran a CONUS week in 40 minutes, against 1,760 s for the first 300 s alone with a global controller (README.md:126–138).
3. **A masked lane costs as much as a busy one** (capacity_chem.jl:4–10). Inactive lanes must be compacted out, not masked, on every backend where the cost is per lane.
4. **Padding must duplicate a real cell**, never zeros: `log(PS/Pc)` on a zero lane produced not-a-number and poisoned the error estimate (capacity_chem.jl:353–364). spec/partitioning.md §3.1 rule 2 already says this, and EarthSciAST pads by repeating lane 1.
5. **Pre-gathering cell-local forcing once per refresh was the largest single gain** (first-hour allocations 219.7 GB down to 4.61 GB; README.md:138). EarthSciAST's `gather_lane_inputs` / `eval_gathered_into` is the upstreamed form of this; EarthSciIntegrator's lane pool uses it. A batched design must keep the gather out of the per-call path.
6. **A per-lane `t` was avoided on XLA** because it moves forcing time interpolation into the per-lane tier (tools/level_subcycle.jl:8–21). On the native tape U19 makes per-lane time cheap; on device it is a cost to measure.
7. **Accept on the not-a-number-safe maximum over real lanes**, `reject = !(worst <= 1)`, when one decision covers several lanes (bucket_chem.jl:208–260). Under per-lane control each lane decides alone and the question disappears.
8. **Compile cost:** gathers instead of slices (894 s to 207 s, COMPILE_COST.md:9–27); trace size linear in right-hand-side call sites, so the right-hand side should appear once inside a loop; XLA `while` bodies run 2.0–3.6 times slower than straight-line code on CPU but compile in time independent of trip count; every capacity is a separate compile (DIFFERENTIABILITY_PLAN.md:1020–1061). Each XLA:CPU compile holds 1–2 GB of native memory.
9. **Accelerator portability:** the frozen device loop (tools/frozen_device_loop.jl; rx_traced_integrator.jl:819–832) runs one program per half macro step with a static trip count, neutralising dead iterations with `ifelse` on a live count, and pads with the last real `dt`. It was slower on CPU (2.0 times) and meant for GPU. Host-lifted adaptive loops (tools/adjoint_gradient.jl:851–898) are not bit identical to the traced ones (2.8e-10), because the same step in a `while` body is a different floating-point program.
10. **Determinism:** an XLA:CPU threading race produced not-a-number in one cell (adjoint_gradient.jl:39–52); fixed-order partial reductions at the executor seam (tools/shard_exec.jl:24–123) are what kept results reproducible.

What EarthSciIntegrator should absorb rather than reimplement: the symbolic block-Jacobian gather plan and its validation (tools/reactant_handoff/rx_sym_block_jac.jl:1–288) for the device path, since it turns the band scatter into two static gathers; the capacity ladder (only reachable capacities compiled, bucket_chem.jl:88–93); and the frozen-trip-count device loop with recorded-sequence replay, for adjoints on device. The lane gather itself is already upstream in EarthSciAST.

## 5. Goals and non-goals

Goals:

1. Evaluate the documents of many independent units in one lane-program call, so that the fixed cost of a call and of each tape instruction is shared.
2. Keep every unit's numerics: its own time, step size, controller, accept or reject, Newton iteration, convergence, holds and located regimes, exactly as the scalar path computes them.
3. Bit for bit identical results to today's sequential path on the host, for every lane capacity, batch composition and thread count (spec/partitioning.md §2.3, D97, D208). Rule mode in particular stays bit identical.
4. Apply to every construct the planner certifies as made of independent units, through one mechanism; no case-specific code.
5. A structure that maps onto a fixed-capacity device program later (whole-step XLA milestones M3 to M5; architecture.md's M5g).

Non-goals: a scalar compiled-code backend; changing any numerics (per-lane convergence where the plan has one convergence test, for example); batching across units that the planner says couple.

## 6. How it fits the architecture and roadmap

- **Layers.** Batching is a runtime concern below the plan: the planner certifies independence (locality, coupling, structure; rule 23 for groups), the run config may choose capacity, and the runtime decides how units share calls. Results do not depend on it, so it is like threads (D99): not a numerics key.
- **Partitioning.** It is spec/partitioning.md §3 applied beyond `dt_scope` leaves. The lane pool's rules 1–5 become the contract for every batched construct; §3.2's pool step becomes the definition of a tier-B lock-step step.
- **D208 is reopened, narrowly.** D208 rejected running a grouped subcycle's groups through one lane program because "the groups take different substeps at different times". U19 per-lane times and the Batcher's grouping of requests answer exactly that: lanes at different times share one call, and lanes that ask for different documents simply go in different calls. D208's threads stay; batches become the unit handed to threads (§12).
- **D179 and D224/D227 are not reopened.** A `cell_block` leaf still has `dt_scope: global` and column-class operators still refuse `cell`/`shard` lanes: batching does not create new per-cell numerics, it evaluates units that already exist (groups, solve blocks, `dt_scope` units) together. Column-class operators are evaluated through `Columns` lane programs, which gather argument reads across levels as cell programs already do (D196).
- **Whole-step XLA and GPU.** Tier B (§7.2) is the host twin of a device program: one lane-vector kernel written once against the `StepExec`-style trait, run on the host and in XLA, as xla_step.rs does for explicit steps. The whole-step XLA design builds it in order: M3 gives the batched linear algebra (block LU and `BlockReduction` as straight-line elimination over lanes), M4 the Newton `while_` and accept/reject control, but with one global controller; per-lane control (masks, per-lane time, live counts, fault flags with host replay) is its M5 ("per-cell `dt_scope` lane pools, U19, U13 §5; `subcycle` / `every`"), which is where grouped subcycles as lanes land, and what M5g's "lane pools at fixed capacity" means for Julia. On device the agreement rule with the host is tolerance (architecture.md §7.8), but by the decision of §1.1 a result must not depend on lane capacity, padding or which lanes share a call, on device as on the host (spec/device.md §7 has since relaxed this on a device to agreement to rounding, D298): lane kernels may not reduce across lanes, and XLA must not be allowed to reassociate within a lane differently by batch shape.
- **Roadmap placement.** Stages 1–3 (§13) are host work, alongside M7 (EqWeFiC). Stage 4 needs the whole-step XLA design's M3 (batched solves) and M4 (Newton and adaptive control) and is its M5 for lanes; M5g is the Julia counterpart.

## 7. The lane-batch model

### 7.1 Units and the certification gate

A **unit** is one independent integration or solve: a `dt_scope: cell` cell, a `dt_scope: shard` shard, a group of a grouped subcycle, a block of a relax node grouped by its `group` sets, or a cell of a pointwise solve. Units are batchable when the plan already proves that a unit's result depends only on its own inputs:

| Construct | Certification already in the plan | Batched? |
|---|---|---|
| Leaf under `dt_scope: cell` / `shard` | locality pointwise in every operator (rule 19), `block_diagonal` | Yes (exists: lane pool) |
| Grouped subcycle (`group`) | groups do not couple (rule 23), `writes` known per group | Yes: each group a lane |
| Leaves, maps, solves inside a group's child | evaluated at the group's cells (D196), cell program exists for the document | Yes, through the group's lane |
| Relax with `group` sets | passes stop per group (D174), residual blocks independent (`structure.block`) | Yes: already compacted by cell list (D190); stage 3 raises capacity and batches across levels |
| Newton solve, one convergence test | D217: one test over all unknowns | Evaluations batched across blocks (already done on threads); convergence stays single |
| Located switches (`tolerance.locate`) inside a group | per group, per located element (D212) | Yes, per lane (§8.4) |
| `switching` leaf (shifted surfaces) | whole-leaf location | No (§8.6) |
| Stencil or coupled leaves, `global` leaves | coupling across cells | No |
| `cell_block` leaf (`dt_scope` global) | blocks share one step size | Its Jacobian blocks are batched (`BlockLu` already lane-innermost); no per-lane control |

The gate is the existing certification. When a construct is not certified, it runs as today. There is no other condition and no named-operator check.

### 7.2 Two execution tiers

**Tier A, rendezvous batching (host, first).** Each unit runs today's scalar code, unchanged, on its own lane (an operating-system thread, as the lane pool does now). When it evaluates a document, it posts a request to a `Batcher` and waits; when every active lane has posted, the requests are grouped by document, forcing epoch and parameter bits and served by one `eval_times_into` per group, each lane at its own time. Control flow, step sizes, Newton iterations, holds and location all stay in the scalar code, so divergence costs nothing extra: lanes that ask for different documents go into different calls, and lanes that are doing linear algebra or bookkeeping simply post later. This is the existing lane pool generalised (lanes.rs:820–963, scope.rs:741–866). It needs:

- a request kind for `Columns` lane programs whose lane inputs are gathered from the posting lane's own state (a group's state copy), as cells.rs's `CellCopy` does from one whole-domain `u`;
- the scoped evaluation path (`Document::eval_with_scope_inner`, planned.rs:1128) to post to the current batch instead of calling a capacity-1 cell program, when a batch is active on the thread;
- grouped-subcycle dispatch to start one lane per group, `capacity` lanes per executor.

Tier A batches the evaluations, which are where the time is (§2). It does not batch linear algebra or controller arithmetic, and it does not map onto a device.

**Tier B, lock-step lane kernels (host twin of a device program).** The method's step is written once as a lane-vector kernel over `L` lanes in struct-of-arrays form, against a small execution trait run on the host and in XLA (the `StepExec` pattern of xla_step.rs). Each lane carries its control state (§7.3); a pool step (spec/partitioning.md §3.2) makes one attempt per active lane, stages and linear solves computed across the batch, each lane accepting, rejecting or retiring by its own decision. Tier B batches everything, including `W` assembly, factorisation and the error norm per lane, and is the form a device runs. It is new code, and it must be bit for bit equal to tier A per lane, which constrains it to the scalar path's operation order (rule 3: fixed contraction).

### 7.3 Per-lane control state

Per lane, all in f64 (spec/run-config.md: time, step size, norms always f64):

- unit identity (cell coordinates or group index), current time `t`, step size `h`, the interval end and the next stop;
- controller state (spec/methods.md §8.6): previous error ratio, `reject_last` (KPP's FacRej), accepted, rejected and right-hand-side counts, first-same-as-last value;
- solver phase: stage index; for Newton, iteration count, previous increment norm, chord state (D220); for step doubling, which of full step and halves; for location, the locator's bracket and iterate count (D212, D214) and the pre-switch-check state (D215, D223);
- held values captured at trial start (D209) and the regime at trial start, midpoint and end;
- the Jacobian reuse key (D219);
- return code and fault.

In tier A this state is the scalar code's local variables on the lane's thread. In tier B it is arrays over lanes, and the phase becomes a small integer per lane.

### 7.4 Masking against compaction

The native tape and XLA both compute every lane of a call (EarthSciAST pads lanes `n..L` by repeating lane 1; a masked device lane costs a busy one). So:

- **Host (tiers A and B): compact by cell list, never mask.** A cell program call takes its cells as a run-time list; the active lanes' requests are packed into the first lanes of a call; the remainder is padded with a copy of lane 1 (rule 2). A request group larger than the capacity is split into calls of full capacity.
- **Capacity ladder.** Because padding costs full price, a call with few active lanes should use a smaller program. Build lane programs at a small set of capacities (proposed: 1, 8 and the group count rounded to a multiple of 8, measured in §2) and pick the smallest that holds the request group. Only capacities actually reached are built (ReSEACT bucket_chem.jl:88–93).
- **Device (tier B on XLA): masked chunks with a live count** inside one program, as the frozen device loop does, with compaction between chunks by a gather-index input (architecture.md §7.8). Measured masked waste in ReSEACT was 20–28%.

### 7.5 Divergence

Lanes diverge in time (different step sizes), in phase (stage, Newton iteration, trial, locate iterate) and in regime (different branches of `ifelse` in the documents, which the tape already evaluates as selects for every lane).

- In tier A divergence of time and phase costs only grouping: requests for the same document at different times share a call (U19); requests for different documents go in separate calls of the same rendezvous. The cost is that a rendezvous waits for the slowest lane's non-evaluation work.
- In tier B a pool step advances every lane by one attempt. Lanes in rarely-used phases (location iterates, D223 quarter-step diagnostics) are served by sub-batches: the step asks each lane for its next request, groups requests by document as the Batcher does, and runs one call per group. Lanes whose phase is long (a Newton solve that needs 80 iterations in two levels while others take one) leave the others idle; under compaction idle lanes cost nothing on the host, and on device they cost their masked share.
- Lanes that finish early retire; a retired lane is refilled only where the construct has more units than lanes (a pool of `dt_scope: cell` cells). A grouped subcycle with 59 groups and capacity 64 has no refill: the batch shrinks as levels finish and the capacity ladder follows it down.

## 8. Per-construct design

### 8.1 Adaptive Rosenbrock, ERK and θ leaves (including the KPP controller)

- **Tier A:** the leaf's `invoke` on each lane is today's code. Each stage's right-hand side, the Jacobian and the time derivative are batched requests. The KPP controller's restart on every invocation (D222, leaf.rs:2057–2070) means all levels of a gas-chemistry group start at the same time with the same `dt0`, so the first attempt of every lane is at one time; later they spread out, which U19 absorbs.
- **Tier B:** the step kernel per lane: `W_ℓ = I/(h_ℓ γ) − J_ℓ` assembled from the batched Jacobian document output (band points, the same scatter `leaf_points` gives), factored by `BlockLu`/`SparseBlockLu`/`BlockReduction` across lanes with per-lane success; stages as lane vectors; per-lane error norm summed in species order within the lane (§2.3); per-lane controller update. The KPP rule, the I/PI/PID arithmetic and the factor bounds are elementwise and port directly. A singular `W` rejects only its lane (§3.4).

### 8.2 Newton and relax solves

- **Relax nodes with `group` sets** already evaluate only the unstopped blocks' cells (D190). Inside a grouped subcycle they run once per group lane; in tier A their residual and frozen evaluations are batched requests of the group lanes (8 bins per level times up to 59 levels). `last_pass` (D221) evaluates observeds at each block's last-pass start: a batched request like any other.
- **Holds** (D209): the hold scope becomes per lane. In tier A it already is, because it lives in the lane thread's scoped storage (`TrialHoldScope`, forcing.rs:75–205); the batched request must carry the lane's held values, which the per-lane state view does (held states are extra inputs, `eval_cells_with_extra`).
- **Chord** (D220) and **reuse_jacobian** (D219): per-lane state (last Jacobian and its key); tier A keeps them in the lane's scope (`JacReuseScope`, leaf.rs:185–230); tier B keeps a per-lane flag "refactor" and factors only the flagged lanes, compacted.
- **Newton solve nodes with one convergence test** (D217) are not split into per-block convergence. Their residual and Jacobian evaluations over blocks become one batched call per evaluation (replacing a thread scope per evaluation, algebraic.rs:1150), and their linear solve uses `BlockLu` across blocks of one shape (algebraic.rs:1403 today solves block by block).
- **Bounded solves** (D225): exact held steps are per element; unchanged.

### 8.3 Batched linear solves

`BlockLu`, `SparseBlockLu` and `BlockReduction` already factor all lanes per operation. Two extensions: (a) a per-lane success vector instead of one boolean (linalg.rs:1418, reduction.rs `Option<AcceptedReduction>`), so a failed lane alone retries with pivoted LU and the others keep their factors; (b) in tier B a gather of the lanes' Jacobian blocks into lane-innermost storage, which is the band-point scatter already used (`JacScatter`, planned.rs) with the lane as the cell index. On device the elimination is the D203–D205 straight-line lane-vector form in one-trip `while` loops of about 32 work units.

### 8.4 Switch location and events per lane

Located regimes in grouped subcycles (`tolerance.locate`, D212, D214) are per group and per located element. In tier A each lane runs `locate_regime` (schedule.rs:4146) unchanged; every iterate is a re-run of the trial, whose evaluations are batched with whatever the other lanes are doing. The trial rules stay exactly as specified:

- D215: a trial or iterate has crossed when the regime at its midpoint or its end differs from the start; the event trial runs the second half alone and is accepted without the error test; a step-doubling check at the unswitched end runs before advancing.
- D223: a failed pre-switch check whose single substep crosses runs four quarters over the same prefix in the starting regime.
- D303: one run past the switched end, by a fixed share of the crossing trial, gives the event trial's end and the next trial's regime (it replaces D228's run at a jump).

These are control flow in the lane's code, so tier A needs nothing new. In tier B they are phases of the lane state machine; the quarters of D223 and the locator iterates are the rare phases served by sub-batches (§7.5). The per-lane mask of located elements (schedule.rs:3755, :3979) is per lane already.

The `switching` leaf (shifted surfaces, switching.rs) locates a crossing in any cell for the whole leaf with one step size; it is not batched, since its cells share one step.

### 8.5 Maps and observeds

Maps restricted to a group and observeds read inside a group's child (held values, `tolerance.hold`, frozen residuals, limits such as `astem_dtmax`) are document evaluations at the group's cells: batched requests in tier A, lane-vector calls in tier B. EarthSciAST has no per-lane observed output (only written states return), so an observed is evaluated as today, through a document whose states are the observeds (`observed_document`, numeric.rs), which a lane program serves like any right-hand side.

### 8.6 Not batched

Stencil, coupled and `global` leaves (their cells share a step size and couple); the `switching` leaf; whole-column Jacobians (one call each); adjoint and sampled runs in the first stages (the group thread path already refuses them, schedule.rs:5085).

## 9. Bit identity and how to test it

The guarantee: on the host, every batched run gives the same bits as the sequential run of today, for every lane capacity, batch composition, capacity ladder and thread count, in rule mode and tolerance mode.

Why it holds:

1. EarthSciAST lane programs are lane exact: each lane equals the whole-domain program at its cell, for every capacity and padding (U3; partitioning.md §3.1 rule 4). The cell program the scalar path uses today is itself a `Columns` lane program, so a capacity-1 call and a capacity-64 call evaluate the same instructions.
2. Tier A runs the scalar code unchanged per lane; only who issues the tape call changes.
3. Rule 5: a failed call is re-run lane by lane (`eval_requests`, lanes.rs:741–753), so a fault in one lane does not change another.
4. Results merge in group order (D208), counts are integers.
5. Tier B must reproduce the scalar operation order exactly, with no contraction (rule 3); it is tested against tier A lane by lane.

Tests:

- Run the MOSAIC column (p364 and the tolerance-mode plan) with batching off, capacities 1, 3, 8, 64, and threads 1 and 16; compare every state at every output time bitwise, and the tape records.
- Extend tests/subcycle_groups_runtime.rs, tests/tolerance_trials_runtime.rs, tests/algebraic_runtime.rs and tests/switching.rs with a capacity sweep; extend conformance_m3.rs's invariance check to grouped subcycles.
- A test that forces a lane fault (a not-a-number in one group) and checks the other lanes' bits.
- A test with lanes at mixed times where a document has a time-dependent observed without a per-lane form (EarthSciAST returns `MixedTimes`), checking the fallback.

## 10. EarthSciAST interface needs

Everything needed for tiers A and B on the host exists in 0.20.1: `lanes(LaneKind::Columns {..}, capacity)`, `eval_times_into`, `lane_inputs` / `gather_lane_inputs` / `eval_gathered_times_into`, the public `LaneLayout` and `TileLayout` (block offsets, sets, storage, strides), which are enough for the runtime to gather each lane's column from its own state view (the logic of cells.rs's `CellCopy`).

One small optional addition would avoid duplicating that logic: **`CellProgram::eval_cells_from`**, `eval_cells_into` with one whole-domain `u` (and `aux`) per lane instead of one for all, and per-lane times. Without it the runtime builds its own column maps from the public layouts.

For the device path (stage 4) EarthSciAST would need an XLA fragment of a lane program (today `rhs_program_compiled(.., Xla)` refuses lane and cell programs, and `xla_fragment` is whole domain). That is a larger ask: it extends the whole-step XLA design's M0 fragment API (caller-supplied inputs, traced `p`, fault vector) to lane programs, and is needed by its M5.

## 11. Planner, run-config and plan changes

- **Recommended: automatic when certified, with a run-time option to turn it off, and no numerics key.** Batching changes no result (§9), so by D99 it is like threads: a command-line or `RunSpec` option (`--lanes <n>` / `set_lanes`), not a run-config key. Default on for host runs once stage 1 passes its bit-identity tests.
- The existing leaf key `partition.lanes` (spec/run-config.md l.307) keeps its meaning for `dt_scope` leaves. Optionally allow it on a grouped subcycle node as a capacity hint, with the same "changes no result" statement.
- **No planner change in stages 1–3.** Certification is read from what the plan already holds (`group`, `writes`, `structure.block`, locality). The spec gains one paragraph in spec/partitioning.md extending §3's rules to grouped subcycles and solve blocks, and a decision entry recording that D208's rejection is reversed for batched evaluation while its threads stay.
- Remove run-config l.192's ban on `cell`/`shard` leaves inside a grouped subcycle only if a later stage needs nested pools; not proposed now.

## 12. Threading

Threads and batches compose: a batch is a set of lanes driven together, threads run different batches. For a grouped subcycle with `G` groups, capacity `L` and `T` threads, the groups are split into `ceil(G/L)` batches, handed to threads costliest first (D216). With 59 levels and `L = 64` a single column is one batch and the speedup comes from batching alone; a 3-D domain (thousands of columns times levels) has plenty of batches for every thread. In tier A a batch of `L` lanes uses `L` operating-system threads that sleep while not serving, as the lane pool does today (scope.rs:856: threads × capacity); the thread pool count `T` bounds how many batches serve at once. D208's merge in group order is unchanged.

## 13. Staged implementation plan

Each stage keeps results bit for bit identical on the host and is tested as §9 says before the next starts. Gains are for one thread on the profiled column unless stated, from §2's numbers.

**Stage 0: stop copying the whole state per call (small, independent).** In `Program::eval_cells_with_extra` (numeric.rs:850) copy only `read_map`, or only the listed cells' columns; in `PlannedOperator::rhs` and `jac` (planned.rs:2196, :2325) write back only the unit's rows when a scope is active (as `jac_over` already does with `leaf_points`); in `group_doubling` (schedule.rs:3794) copy only the group's DOFs. Expected: at one cell per call the gas-chemistry right-hand side goes from 92.5 to about 53 µs and its Jacobian from 614 to about 490 µs; each MESA frozen-residual call saves about 95 µs and each ASTEM Jacobian call about 11.6 ms. Roughly 5–8% of the step. This is worth doing whatever else is decided.

*As implemented (D233), the group-local part:* a grouped subcycle's groups keep only their own values. The groups a thread runs, alone or as lanes of a lock-step batch, share one copy of the subcycle's start state, each group's values placed there while it runs (a lane's for the length of each evaluation, through `LeafSpec::bound_over`) and put back after; `GroupDone` holds the group's values at its written DOFs and its leaves' persistent state; a leaf's model-sized output and argument buffers are the calling thread's, taken per call, so no group leaf keeps a model-sized buffer; `group_doubling`'s trials, `probe_quarters` and `locate_regime` run in place from the group's values, and `first_pair` keeps its right-hand side at the error elements; limits and switching documents are read through `FrozenEval::limit_value` and `values_by`, which a plan's documents evaluate at the group's cells reading only those cells' runs. Results bit for bit unchanged.

**Stage 1: groups of a grouped subcycle as lanes, tier A, gas chemistry first.** New: a `Columns` lane document (`LaneDoc` variant) that gathers each lane's column from the posting lane's own state view and keeps pre-gathered inputs per batch (refreshed when the forcing epoch or parameters change); a Batcher request for it; `Document::eval_with_scope_inner` posting to the thread's batch when one is active; grouped-subcycle dispatch that runs a batch of up to `L` groups as `L` lane threads sharing one Batcher, batches handed to the existing group threads. Capacity ladder 8 and 64 (measured knee, §2.3). Expected: gas chemistry from 0.19 s to about 0.02–0.04 s per step on the column (per cell-step 12–27 µs instead of 690–890 µs; the dense 64×64 LU per level is unchanged); about 5% of this column's step, and the gas-chemistry evaluation cost of 3-D rule-mode runs cut 30–70 times.

**Stage 2: everything else evaluated inside a group, and solves.** With stage 1 in place every scoped evaluation of a group's child (held values, maps, Kelvin Newton solves, `mesa_phase` relax passes, `astem_dtmax`) posts to the batch with no further code. Add: relax outside groups (`mesa_entry`, `mesa_solve`) through the ladder instead of `RELAX_CELL_CAPACITY = 16`; solve teams (D217) batched instead of a thread scope per evaluation; `BlockLu` across blocks of one shape in `algebraic.rs:1403`. Expected on this column: about 10–20% of `mesa_phase` and 10% of the outside relax solves (MESA documents are intrinsically costly, §2.3), ASTEM held values 46 µs to under 2 µs per call; together perhaps another 5–10% of the step. In tolerance mode, where trials and locate iterates multiply the scoped evaluations (16,777 trials on the column, D208), the share of overhead-bound calls is larger and so is the gain; to be measured.

**Stage 3: lock-step lane kernels on the host (tier B).** The Rosenbrock (including KPP), ERK and θ step as lane-vector kernels written against an execution trait (the `StepExec` pattern), per-lane control state arrays, per-lane success in `BlockLu`, `SparseBlockLu` and `BlockReduction`, batched `W` assembly from the Jacobian document's lane output. First for leaves under grouped subcycles and `dt_scope: cell` pools (replacing thread-per-lane), then Newton and relax phases, then location phases. Expected: removes the rendezvous and thread overhead, and batches the per-level LU and controller arithmetic (on the column, the 277 dense 64×64 factorisations per step become SIMD across levels, an estimated 4–8 times faster); the main purpose is that this is the form a device runs. Tested lane by lane against tier A, bitwise.

*As implemented (D232), first part:* lock-step batches of the groups of a grouped subcycle in rule mode whose children are one adaptive Rosenbrock leaf in the transformed form (KPP's controller included). The Rosenbrock step is split into phase functions that the scalar step and the lane kernel both call (`rosenbrock.rs`), the kernel is written once against an execution trait (`ros_lanes.rs`, `RosLanes`; host instance `leaf_lanes.rs`), and the leaf's step-control loop is split into helpers the scalar loop calls too, so tier B equals the scalar path by construction rather than by a second copy. Evaluations are rounds: a collect pass runs each lane's scalar evaluation code and records its cell-program request, stage 1's `serve_requests` serves them in lane-program calls, and a replay pass takes each lane's served columns when its request matches bit for bit. Not yet: the tolerance-mode controller (`group_doubling`), ERK and θ leaves, Newton and relax, per-lane switch location, `dt_scope: cell` pools, and SIMD factorization across lanes (each lane still factors its own `W`). Lock-step supersedes the pooled form for the subcycles it serves; the pooled form stays as an opt-in (`--pooled-lanes`) for the others.

**Stage 4: device.** Tier B kernels lowered to XLA inside whole-step XLA, after its M3 (batched linear solves) and M4 (Newton `while_`, global accept/reject), as its M5 (per-cell lane pools and subcycles), with masked chunks and live counts, compaction by gather-index inputs, fault flags with host replay (D202), straight-line lane-vector elimination in one-trip `while` loops (D203–D205), and ReSEACT's symbolic block-Jacobian gather. Needs an XLA fragment of a lane program from EarthSciAST (§10). Agreement with the host to tolerance (architecture.md §7.8); bitwise run to run and, by §1.1, independent of lane capacity and batch composition. Gains not estimated here: per-document XLA could not be timed for lanes (§2.2), and device floors (ReSEACT's 3 ms per call on XLA:CPU) must be measured on the target device.

## 14. Risks and open questions

Risks:

1. **The step this profile measured is dominated by documents batching does not help.** ASTEM and MESA cost 37–356 µs per cell intrinsically (§2.3). If the goal is this column's wall time, stage 0 plus an investigation of those documents comes first; batching is the right investment for 3-D, tolerance mode and the eventual device path.
2. **Rendezvous stalls (tier A).** A batch waits for its slowest lane's non-evaluation work (a dense LU, a long Newton tail). With 59 groups and very uneven work (two MESA levels take 80 passes, 31 take one) batches shrink to a few lanes, where the capacity ladder helps but the per-call saving disappears.
3. **Operating-system threads per lane.** Tier A uses `L` threads per batch, sleeping while not serving, as today's lane pool does. At `L = 64` and 16 group threads that is 1,024 mostly idle threads; acceptable on a node, not elegant. Tier B removes them.
4. **Memory in 3-D.** `groups_parallel` copies the whole model state per group (schedule.rs:4402); a batch of 64 groups would hold 64 copies. Stage 0's group-local copies are a prerequisite for 3-D. *Done (D233):* one copy per thread, the groups' own values only.
5. **Bit identity of tier B.** It must repeat the scalar code's operation order exactly; any reassociation breaks the bitwise tests. The tests catch it, but it constrains how vectorised kernels may be written (no contraction, no tree sums inside a lane where the scalar code sums in order).
6. **Mixed-time refusals.** No measured document refused per-lane times, but a document with a state-free observed of `t` and no per-lane form would fall back lane by lane (rule 5) and lose the batch; the fallback should group lanes by equal time instead, as the specification allows (§3.3).
7. **Forcing epochs.** Lanes on different forcing sets need separate calls (§3.3); within one macro step all groups share an epoch, so this matters only for `dt_scope` pools.

Questions raised by the proposal, and their answers:

1. **Being investigated separately:** the per-cell cost of the MESA and ASTEM documents in EarthSciAST's native tape (§1.1).
2. **Resolved:** D208's rejection is reversed for evaluations only (D231).
3. **Resolved:** tier A first; tier B is stage 3.
4. **Resolved:** automatic where certified, with the run-time option `--lanes` / `set_lanes`; no run-config key.
5. **Resolved:** no; results are independent of lane capacity and batch composition on every device.
6. **Resolved: the whole-step XLA design.** It is [`design_whole_step_xla.md`](design_whole_step_xla.md); stage 4 follows its milestones (§1.1, §6).
7. **Resolved for now:** a fixed ladder of 8 and 64; a per-document calibration at load is future work.
