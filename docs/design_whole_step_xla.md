# Design: whole-step XLA compilation (Rust)

**Status:** design note, written 2026-12-07 for the Rust backend, before any of it was implemented, and kept as written apart from file locations. The normative text is [`../spec/device.md`](../spec/device.md), which holds wherever the two differ; [§10](#10-where-the-specification-differs) lists the main differences. Milestones M1 and M2 were implemented afterwards (D202–D206).

The measurements and estimates below are the design's own, as of its date: one 40 × 40 × 40 thunderstorm run (EqWeFiC, "the storm") on one CPU core. They explain the design's choices and are not claims about the current code.

**Goal:** one XLA program per integrator step, or per run of K steps up to the next output, forcing epoch or tstop. The model state stays in XLA between calls; the host touches it only for output, forcing refreshes and fallbacks. The design is general: any run config and any document. The storm is the benchmark, not the target.

**Code read:**
- EarthSciIntegrator `fc3b6085`: `split.rs`, `leaf.rs`, `schedule.rs`, `solvers/{implicit,linalg,reduction,erk}.rs`, `operator.rs`;
- EarthSciIntegrator docs: architecture §6–7.8, D15, RFC U13;
- EarthSciAST `04833b86b`: `tape/xla_emit.rs`, `range/xla.rs`;
- xla-rs 0.5.x's public API.

**Evidence:**
- "task A": a profile of the integrator's host overhead on the storm;
- "task B": a study of the time inside XLA on the storm;
- [`design_shared_layout.md`](design_shared_layout.md).

The profiles behind tasks A and B are not in this repository.

## 0. Where this already sits in the architecture

The integrator's architecture already decides this, for Julia (D15, architecture §7.8, RFC U13):
- Each leaf step is one XLA program. That covers stages, linear solves, error norm and controller, traced by Reactant from the integrator's own kernel code.
- The documents enter as **emission fragments**: host-only callables that emit a document's ops into the caller's trace.
- Precedent: reseact's `rx_traced_integrator.jl` ran SSPRK43, Rosenbrock23 with a batched 13×13 block solve, the PI controller and adaptive `while` loops as one program per macro step.

D15 deferred the Rust version ("Rust GPU comes after v1 (`XlaBuilder`)"). This design is that Rust version, done now for CPU speed instead of GPU reach. It follows U13 wherever Rust allows, so the two bindings stay one design.

### What xla-rs 0.5 offers, and lacks

| Has | Lacks |
|---|---|
| `XlaBuilder` | `call` (sub-computation invocation) |
| `while_`, `conditional`, `reduce`, `sort` | — |
| `dynamic_slice`, `dynamic_update_slice`, `gather` / `scatter` | — |
| `setup_alias` (input/output aliasing) | — |
| `custom_call` | — |
| `execute_b`, whose outputs are `PjRtBuffer`s that can be fed straight back as inputs | — |

Two consequences:
- **No call:** a fragment is **inlined** every time it is used, so the program's structure (loops vs unrolling) decides how many copies of each document the module holds (§5).
- **State stays resident without any xla-rs patch:** the output buffer of one call is the input buffer of the next, and `setup_alias` donates it. X1, the zero-copy host-buffer patch, is not needed on this path.

## 1. Architecture and the IR boundary

### 1.1 Who owns what

| Layer | Owns | Emits |
|---|---|---|
| **EarthSciAST** | Documents: their RHS, Jacobian/band, held and map programs | **Fragments**: emit one program's ops into a caller's `XlaBuilder`, from caller-supplied input ops |
| **EarthSciIntegrator** | Methods, stages, substeps, linear and nonlinear solves, controllers, the schedule tree, output, forcing epochs, fallbacks | The **step program**: loops, stage algebra, solves, and the calls into fragments |
| **Host driver** (EarthSciIntegrator) | Calls the step program for K steps, refreshes forcing, writes output, replays on fallback | — |

The boundary is the same as U13's: a fragment is the only way a document gets into the step program, and the integrator never sees inside it.

### 1.2 The fragment API (EarthSciAST)

```rust
// Built once per (program, binding), host-only, immutable.
let frag: XlaFragment = rhs_program.xla_fragment(&FragmentSpec {
    binding: &StateBinding,      // design_shared_layout §1: slot + offset per variable
    outputs: Outputs::Du | Outputs::Observed(..),   // RHS, band/Jacobian, held, map
})?;

// Called any number of times while building the step program.
let du: XlaOp = frag.emit(&builder, FragmentArgs {
    slots: &[XlaOp],             // one flat f64 vector per slot, integrator (column-major) order
    p: XlaOp,                    // f64[params_len], a TRACED input, never folded
    t: XlaOp,                    // f64[] scalar
    forcing: XlaOp,              // f64[f_len], packed column-major (A1)
})?;
// Returns the written blocks (outputs order) and a fault vector (§2.7).
```

What the emitter has to change to support this:

1. **Inputs.** `Emitter::new_opts` currently creates its own `parameter`s. It must instead accept caller-supplied `XlaOp`s. A slot is one flat vector, and the emitter slices each variable out of it (design_shared_layout §2.5, "whole-slot parameter"). Stand-alone programs become `frag.emit` wrapped in a builder that declares the parameters, so there is one code path.
2. **Axis order.** Arrays are emitted in reversed-axis order (A1), so reading a slot and producing `du` are bitcasts. Without A1, every fragment call would carry the transposes into the step program.
3. **`p` stays traced.** The integrator changes `p` inside the step: `bind_dt` parameters (stage Δ_k, substep τ), held inputs passed as parameters, and coupling targets.
   - `hoist` / `constant_slots_in` (`xla_emit.rs:508–736`) may constant-fold only values that depend on neither `p` nor `t`.
   - A fragment declares which `p` entries it reads, so the integrator can build `p` as a concatenation of constants and traced scalars.
4. **Runtime checks.** Fail-closed checks (computed-subscript bounds, fault scans; `RuntimeCheck`) cannot run on the host after each call any more. The fragment instead returns a fault vector of `i32` flags (§2.7).
5. **Emission state per call.** `Emitter` state that is currently per-program (`forcing_param`, `lazy`, hoisted constants) becomes per-call. Hoisted constants are emitted once per builder and cached by builder identity.

Derived documents use the same fragment API: Jacobian/band models (`ac_mtwp/jac`), held programs (`*/held`) and map programs (`PlannedMap`). They are ordinary programs with observed outputs, exactly as in U13 §1. **No derivative logic is added to the emitter:** the planner's band models already are documents.

### 1.3 The integrator side: one stepper, two backends

The integrator should not end up with a second implementation of every method. The Rust stand-in for Reactant's tracing is **generic method kernels**: the step code is written once against a small backend trait and instantiated twice.

```rust
trait Exec {
    type V;      // a vector: &mut [T] slice on host; XlaOp on XLA
    type S;      // a scalar: f64 on host; XlaOp (f64[]) on XLA
    type B;      // a predicate: bool on host; XlaOp (pred[]) on XLA

    // Arithmetic and data movement:
    fn axpy(..); fn lincomb(..); fn copy_runs(..); fn norm(..);
    // Documents:
    fn eval(&mut self, op: OpHandle, slots, p, t) -> Self::V;   // operator rhs, band, held, map
    // Linear algebra:
    fn factor(&mut self, lu: LuHandle, ..); fn solve(..);
    // Data-dependent control flow:
    fn while_(&mut self, carry, cond, body); fn if_(..);
}
```

**Loops:**
- **Fixed trip count** (stages, substeps with fixed `ns`, tableau rows): an ordinary Rust loop. On the host it runs. On XLA it is either unrolled during tracing or, by choice, wrapped in `while_` with a counter (§5).
- **Data-dependent** (Newton convergence, accept/reject, adaptive substeps): must go through `while_` / `if_`. On the host those are just `loop` and `if`.

**Operators.** They are `Arc<dyn Operator<T>>` today, so lowering is an **optional trait method**:

```rust
fn xla_lowering(&self) -> Option<&dyn LowerOperator>;
```

`PlannedOperator` and `PlannedMap` implement it with EarthSciAST fragments. Toy operators, adjoint helpers and any hand-written Rust operator return `None`, which forces the subtree containing them onto the host (§3).

**Why not a separate "step IR" lowered by a second interpreter:**
- It would duplicate every method, including the split node's long list of D-numbered rules (D145, D176–D186, D197, D198, …).
- Those rules are exactly where a second copy would drift.
- Generic kernels keep one source of truth.
- Validation (§6) then mostly tests the two `Exec` backends' primitives, not two method implementations.

**The cost, stated plainly:** today's kernels (`split.rs` `step_stages`, `leaf.rs` invocation, `implicit.rs` `step`, `erk.rs`) are written over `&mut [T]` with workspaces, so they must be ported to `Exec`. That is the bulk of the integrator-side work. It is done method by method (§7). Until a method is ported it stays host-only, which §3's fallback handles.

### 1.4 The driver

```
compile:  step_exe = build_step_program(plan, K_max)    // once, at load
run:      state_buf = upload(y0)                         // once
          loop over host segments:
            K = steps until min(next output, forcing epoch, tstop, end)
            (state_buf, faults, aux) = step_exe.execute_b([state_buf, p_buf, f_buf, K, t0, …])
            if faults != 0 → replay the segment on the host path (§3.2)
            if output due → copy state_buf to host, write sinks
            if epoch boundary → repack f_buf
```

- **K is a runtime input** (an `i32` trip count of the outer `while_`), so changing K never recompiles.
- **The state is donated** (`setup_alias`), so XLA updates it in place across calls.
- **Host traffic:** at the storm's 5-minute output interval, the 6.7 MB state crosses to the host every 25 steps.

## 2. Lowering each integrator construct

### 2.1 Explicit RK and IMEX explicit parts

- **Butcher tables** (`erk.rs`): stage vectors are XLA values; `y + h Σ a_ij k_j` is emitted **in the host's summation order**, so stage algebra can be bitwise (§6).
- **Shu–Osher forms** (SSPRK33, SSPRK104): the same, in their own order.
- **FSAL** carries `k_last` in the loop carry.
- **Stages:** unrolled. Each stage is a different combination, and stage counts are small (≤ 10).

### 2.2 `split_explicit` (§4.11, D175)

Structure of one step:
- Unrolled over the 3 RK stages. Stages differ in Δ_k, m_k, scalar vs `scalar_last`, `frozen_first`, `hold_first` and `finish_last`.
- Each stage's substeps are a `while_` with trip count m_k and τ_k as loop inputs. The substep body is identical across stages except for the held values and τ.
- **Alternative (preferred if compile time binds, §5):** one `while_` over the stages too, with the stage index carried. Per-stage differences become `select`s on scalars and `conditional` for the operator sets that differ (`scalar` vs `scalar_last`, `finish_last`). Then each document appears once in the module.

Each part of the node lowers as follows:

| Part | Lowering |
|---|---|
| Slow tendency (`dyn_slow` + frozen sum) | Fragments evaluated at the predictor `y*`. The frozen sum is evaluated once at `y^n` and carried. |
| Held inputs (D176) | Evaluated once per stage at `y*`; carried into the substep loop as loop-invariant inputs. |
| Fast operators, forward–backward order | Each substep evaluates the fast operators in order. Explicit ones are a forward step. Vertically implicit ones are a θ-step (§2.3) with the stage's slow tendency as a constant. |
| `implicit_after` (D185) | One backward-Euler solve under G (§2.3), then reform the listed states. |
| Slow-only states | `y^n + Δ_k R` after the substeps (`slow_only` DOF runs as static slices). |
| Scalar operators (D178, D181) | Averaged inputs accumulated in the substep carry and divided by m_k; `scalar_last` selected on the last stage. |
| `stage_map` (D184) | Map fragments applied to the stage result. |

Restricting registers to the DOFs a phase touches (item 1, I3) is automatic here. Each `while_` carry holds only what the loop body changes. For the storm that is the fast states, about 330k values, while the moist scalars stay outside the loop.

### 2.3 Implicit leaves: Jacobians and linear solves

**Jacobian.**
- Assemble it from the band-model fragments that exist today (`jac_column`, `jac_reduced`, `lift_jac`'s documents). They are evaluated in XLA and scattered into the solver's slot layout.
- The scatter positions are static (`BlockReduction::entries`, `ColumnLayout`), so the scatter is a fixed `gather` or a concatenation of static slices, built once.
- No tape derivative is needed: the planner already produces Jacobian documents (U6 / U7 band models).

**Linear solve.** The integrator already decides the structure symbolically at plan time (`schedule.rs:1373–1450`): `BlockDiagonal` by interleaved blocks with a `BlockReduction`, `Banded` with a `ColumnLayout`, `CellBlock`, or `Dense`. Each lowers to batched XLA ops **over the lane or column axis**, which is XLA's natural vectorization axis:

| Solver | Lowering | Notes |
|---|---|---|
| `BlockLu` + `BlockReduction` (the storm's 123×123 column blocks) | The **static elimination order** emitted straight-line. Each pivot's `below × next` updates are elementwise ops on `f64[ncells]` slot vectors. Slots are held as one `f64[nslots, ncells]` array (cells fastest, matching `interleaved_blocks`); a pivot's row and column are static slices. | Op count = `BlockReduction::cost()` per factorization. If that is large, emit the pivot loop as a `while_` over a static pivot table with `dynamic_slice` (bounded HLO, small per-iteration overhead). Choose per reduction by its cost at build time. |
| `Banded` (D131) | Batched Thomas / block-Thomas over levels as a `while_` over levels, each iteration vectorized over all columns. Forward elimination and back substitution are two loops of `nlev` iterations. | Same as architecture §6.1's batched Thomas. |
| `BlockLu` dense per cell, `CellBlockLu` | Straight-line batched dense LU without pivoting, as in reseact's `blocksolve` (13×13), for n ≲ 16. Above that, a `while_` over pivots. | |
| Pivoted fallback | Not lowered. | See §3.2. |
| `krylov`, `matrix_free` | Not in this design. Lowerable later (GMRES as `while_`), but needs an XLA preconditioner. | Host-only. |

**Factorization reuse.**
- D198's per-stage Jacobian (`jacobian: "stage"`) already reuses a factorization across substeps. In XLA that becomes "factor before the substep `while_`, carry the factors into it": the substeps then contain only solves.
- With the per-substep Jacobian (today's default), the factorization moves inside the loop body.
- More general reuse (W-methods, holding W across steps) is a run-config choice, unchanged by lowering.

**Equilibration (D194)** is part of the factorization arithmetic, so it is emitted the same way: row-maximum reductions over the slot array and a power-of-two scale (`exponent` via `frexp`-style bit ops, or `log2`/`floor`/`exp2`). It is one fused pass. The 53 ms/step task A measured on the host was allocation and `powi` overhead, which does not exist here.

**Pivot acceptance** (`AcceptedReduction`: partial-pivot check or growth bound, `GROWTH`, `MULTIPLIER`) is a per-block predicate computed in XLA and OR-reduced into the fault vector. The host fallback handles a rejection.

### 2.4 Newton, Picard and PTC (SDIRK, ESDIRK, converged θ, `solve` nodes)

**One `while_` with carry `(z, iter, converged, diverged)`** and predicate `!converged && !diverged && iter < maxiters`:
- The body evaluates the residual fragment, solves with the current W (§2.3), updates z, and computes the convergence rate and norm exactly as `implicit.rs` does (methods §5.2, §15.2).
- **Norms are global reductions.** Emit them as fixed balanced trees, the architecture §7.8 rule, so they are deterministic and match the Julia path.
- Non-convergence and divergence go to the fault vector, unless step control can handle them in XLA (§2.5).

`solve` nodes add bounds (D95), the `recover` ladder and `relax` (D173/D174/D190):
- **Bounds:** projected and semismooth forms are elementwise `clamp` / `select` inside the body.
- **`recover` ladder:** under-relaxation and reverting the warm start, data-dependent but small. Lower it as an outer `while_` over ladder rungs; the host fallback is enough for M4.

### 2.5 Adaptive step-size control

- **Global controller** (`dt_scope: global`): the whole leaf invocation becomes `while_ (t < t_end)` around `while_ (!accepted)`, with the error norm (balanced tree), the PI/I/PID update (methods §8) and the landing rule for interval ends (§10) as scalar XLA arithmetic. This is exactly reseact's structure.
- **Per-cell controllers** (`dt_scope: cell`, lane pools): masked lanes with per-lane time, where each lane advances until all have landed. U19's per-lane time already specifies the semantics. Lowerable, but later (M5).

Fixed-dt leaves (the storm, the WRF-like configs) need none of this.

### 2.6 Forcing and data sources

- `f` is a program input, packed column-major (A1). It is refreshed by the host **between** calls at epoch boundaries, which are already tstops (architecture §7.5), so a call never spans an epoch. K is chosen to land on the epoch.
- Within an epoch, documents blend by the traced `t`, so nothing recompiles.
- Discrete-forcing slots (`discrete` in `range/xla.rs`) are the same inputs.
- Forcing that depends on the state through a host callback (a `map` from a data source that runs Rust code) is not lowerable; §3 applies.

### 2.7 Faults, output and diagnostics

**The fault vector.** Every lowered construct that can fail contributes an `i32` flag. The step program ORs them over the K steps and returns the vector beside the state; a step index records the first failure. Sources:
- a fragment's runtime checks;
- LU acceptance;
- Newton non-convergence or divergence;
- the controller's `dtmin` / `maxiters`;
- a NaN guard (an `is_finite` reduction on the state at the end of each step, which is cheap).

The host maps a nonzero flag back to the host path's exact error by replaying (§3.2). Errors therefore stay the integrator's own, never a device failure.

**Output:**
- The host reads the state buffer at output times. Output never happens inside a call.
- Observed outputs the sinks need are emitted as an extra fragment output at the last step of the call, so they never cost a host evaluation.
- Restart files are written at output boundaries the same way.

**Diagnostics.** `ESI_PROFILE`'s per-document attribution disappears inside one program. Keep a run-config switch `backend: "host"`, so the host-stepped path, with every document still XLA, remains available for profiling and bisecting.

## 3. Fallback: mixing lowered and host segments

### 3.1 What cannot be lowered, at least at first

| Construct | Why | Path |
|---|---|---|
| Operators without `xla_lowering` (hand-written Rust operators, toy operators, the adjoint's products) | No fragment | Host |
| Switching surfaces with event location (methods §16) | Root-finding with state rollback and mode changes; possible as `while_` later | Host |
| Krylov / `matrix_free` / ASM preconditioners, MPI, tiles, distributed reductions | Out of scope (single-process whole domain) | Host |
| Pivoted dense LU fallback, recover ladders beyond rung 1 | Rare and data-dependent | Host replay |
| Adjoint (tape recording, checkpoints) | Separate design (architecture §7.8, "Adjoint") | Host |
| Lane pools with re-sharding (§7.6) | Dynamic composition; U13 §5 handles it with gather-index inputs, later | Host until M5 |
| Interpreter compiler | It is the reference | Host |

### 3.2 Two fallback mechanisms

**Static (plan time): lower the largest subtrees that can be.**
- The planner marks each schedule node lowerable or not, bottom up: a node is lowerable if its method is ported to `Exec`, every operator has a lowering, and its solver is in §2.3's table.
- **If the whole root is lowerable:** one program per K steps.
- **Otherwise:** each maximal lowerable subtree becomes an `XlaNode` inside the host schedule, compiled as a program that advances that subtree over `[t, t+Δ]`.
- **The bridge is design_shared_layout's slot interface.** An `XlaNode` takes the model buffer slot and returns its writes, so the bindings (A2/I2) are what make mixed plans cheap. This is the one place where A2's host-side binding pays off on the XLA path.
- **Fully lowered plans** keep their state resident (no per-call copies). In mixed plans, the state crosses at each `XlaNode` boundary: one copy each way per node invocation, the same cost as a document call today but once per subtree.

**Dynamic (run time): replay on the host.**
- On a nonzero fault vector, the driver discards the segment's result, restores the state from the segment's start (kept on the host, or re-read from the input buffer, which is not donated when `faults` might be raised), and runs the segment on the host path. The host path produces the exact error, or succeeds where the lowered path conservatively refused (for example, the pivoted LU fallback).
- The next segment returns to XLA.
- This keeps every rare branch out of the program and preserves the integrator's error semantics exactly.

**Donation vs replay.** To replay, the segment-start state must survive the call.

| Option | How | When |
|---|---|---|
| **(a)** Donate, and keep a host copy | Copy the state to the host every call. The copy (6.7 MB, 25 steps per call) is cheap. | Default |
| **(b)** Do not donate | One extra device buffer | Simpler; also fine on CPU |

## 4. How the in-flight work fits

| Work | Under whole-step | Recommendation |
|---|---|---|
| **A1 XLA axis order** (running) | **Still essential.** Transposes are inside XLA, and a fragment without A1 carries them into the step program. A1 is also what makes slot slicing a bitcast. | Continue. Prerequisite for M0. |
| **Cumulative integrals as scans** (running) | **Still essential.** It is a compute cost inside the documents (task B: 54–79% of several modules), and it helps the native tape too. | Continue. |
| **Item 1 / I1 persistent workspaces** (running) | Redundant on a fully lowered plan, but the **host path stays** as the fallback, the profiling backend, the native and interpreter compilers, and mixed plans. Also cheap and bitwise. | Continue and land it. |
| **A2 `StateBinding` / `BoundProgram`** | **Reduce.** Its core, programs as pure functions of named slots at canonical offsets, *is* the fragment's input spec (§1.2). Build the binding type once and use it for both the fragment and the host `BoundProgram`. | Land A2's binding type and the native-tape relocation, merged with M0's fragment API. One PR series, not two designs. |
| **I2 programs bound to slots (host)** | Pays for native-tape runs, mixed plans (§3.2) and the host fallback path. About 90 ms/step on the host path only. | **Defer** until after M3. Then do it if native-tape speed or mixed plans matter. |
| **I3 split stepper on bindings** | Fully superseded by M2 for XLA runs; native-only benefit. | **Skip** for now. |
| **X1 zero-copy xla-rs** | Moot: resident buffers and output-to-input chaining need no patch. | **Skip.** |

## 5. Compile time and memory

**Today.** 42 s of load time compiles about 13 separate executables (the per-document programs) for the 40×40×40 storm.

**Module size drives compile time.** Without `call`, each use of a fragment is inlined. Copies of each document per step:

| Structure | `dyn_slow` | acoustic `rhs`/`jac`/`held` | `scalar` / `mp` | Estimated compile |
|---|---|---|---|---|
| Fully unrolled (3 stages × 1/3/6 substeps) | 3 | 10 | 3 / 1 | 3–5 min (XLA compile time grows faster than linearly in fusion count) |
| Stages unrolled, substeps `while_` | 3 | 3 | 3 / 1 | ~1.5–2 min |
| Stages and substeps `while_` | 1 | 1 | 1–2 / 1 | ≈ today's 42 s + solver + algebra ≈ 50–80 s |

**Recommendation:**
- Use `while_` for substeps always, and for stages when module size exceeds a threshold. Make it a builder option with a test that both forms agree bitwise.
- The outer K-step loop is always a `while_`, so K never affects compile time.
- **Executable caching:** if the xla-rs version in use exposes executable serialization, cache compiled step programs keyed by the plan hash. Otherwise this is an upstream ask; not required.

**Cost of a `while_` iteration.** On XLA:CPU each iteration has a fixed overhead: a loop-condition evaluation and, for non-aliased carries, buffer copies. Measured per-call overhead is about 3 ms per *execution* in reseact (survey §4), which is dominated by dispatch and avoided here. Per *iteration* inside a program it is microseconds, provided the carried buffers are updated in place.
- **Risk:** XLA may insert copies of large carried tensors when a loop body reads the old value after writing the new one (e.g. `y^n` and `y` both carried). Keep loop-invariant inputs (`y^n`, held values, factors) as *non-carried* captures, or as carries the body does not update, so buffer assignment can alias them.
- **Check:** M2's acceptance test is that no copy op of a state-sized buffer appears in the optimized HLO's loop body.

**Memory (storm):**

| Item | Size |
|---|---|
| State | 840k f64 = 6.7 MB |
| Carried registers (`y^n`, `y*`, `y`, `R`, frozen sum, averaged inputs) | ≈ 6 × 6.7 MB ≈ 40 MB |
| LU slot array | `nslots × 1600 × 8 B`; a 123×123 banded-and-bordered block has a few thousand slots, giving ≈ 25–65 MB (to measure: `BlockReduction::positions().len()`) |
| Document temporaries | Already in today's per-document executables (peak about 0.5 GB RSS per run); XLA's buffer assignment reuses them across the program |

Expected peak RSS is at or below today's. Large models scale the same way: O(state × registers + slots × cells).

## 6. Validation against the host-stepped integrator

Architecture §7.8 already sets the rule for XLA: **fastest program, agreement with native to tolerance, bitwise run to run on one device** (deterministic-ops mode on). Within that, aim for bitwise wherever the arithmetic order can be kept:

| Level | Test | Expected |
|---|---|---|
| Fragment | A document's fragment inside a test builder vs today's stand-alone XLA program on the same inputs (A1 applied to both) | Bitwise for elementwise and slice code. Reductions may differ by fusion. Investigate any difference rather than widen a tolerance blindly. |
| `Exec` primitives | Each primitive (`axpy`, `lincomb`, norm, block-reduction factor/solve, banded solve) on random inputs, XLA vs host | Bitwise if XLA:CPU does not contract `a·b + c` into FMA. **Verify contraction** (the XLA CPU backend and its LLVM fast-math flags in xla_extension 0.10). If it does contract, set the flag off for validation builds and bound the difference otherwise. |
| Method | Each ported method on the integrator's conformance toy problems (`toy.rs`, `conformance.rs`), `backend: xla_step` vs `backend: host` (documents XLA in both) | Bitwise where the primitives are; otherwise within 1e-12 relative per step. |
| Node | `split_explicit` with explicit fast operators, then with the θ-step, on a small document (a 2-D acoustic toy) | Same as Method |
| Model | Storm 2 h: lowered vs host-stepped XLA, and vs WRF | Same thresholds as the current XLA build: below 4e-5 (dynamics) and 4e-4 (hydrometeors) vs WRF at 1 h; lowered vs host ≤ 1e-9 at 1 h if not bitwise. Report the chaotic 2-h divergence, not as a gate. |
| Determinism | Two runs, same binary | Bitwise (the gate from §7.8, M5g) |
| Faults | Inject: an out-of-range subscript, a forced LU rejection, a Newton cap | Host replay produces the host path's exact error or result |

EqWeFiC's sweep of comparisons over its components and couplings is unaffected: `esm test` integrates with diffsol and does not use this path. Run it only if A2 touches the native tape.

## 7. Phased PR plan

Each milestone ships behind a run-config switch (`"backend": "xla_step"`, default `"host"`), and each one is useful on its own.

| M | Repo(s) | Content | Useful because |
|---|---|---|---|
| **M0** | EarthSciAST (after A1 + scans land) | Fragment API (§1.2): caller-supplied inputs, traced `p`, the fault vector, per-call emission state. Merge with A2's `StateBinding` type. Stand-alone programs reimplemented on fragments, bitwise identical. | One emitter path; multi-document XLA programs become possible for any client; also gives the Julia U13 interface a Rust counterpart. |
| **M1** | EarthSciIntegrator | `Exec` trait with host and XLA backends; the driver (§1.4) with resident state, K-step `while_`, output, forcing epochs, host replay. Fixed-dt explicit leaves (`ForwardEuler`, `SSPRK*`, `RK4`, `WRF_RK3`, `Tsit5` with fixed dt) and `sequence` / `strang` of them. Static lowerability marking. | Any explicit-only model (transport, advection tests) runs fully in XLA. Proves the driver, donation, faults and the K-loop. |
| **M2** | EarthSciIntegrator | `split_explicit` with explicit fast operators: stages, the substep `while_`, held inputs, scalar ops, `finish_last`, `frozen_first`, `hold_first`, `stage_map`, `slow_only`. | Forward–backward split models without vertical implicitness. Also brings the storm's whole outer structure into XLA, with the θ-step as an `XlaNode` boundary (mixed plan, §3.2). |
| **M3** | EarthSciIntegrator | Linearly implicit solves in XLA: Jacobian assembly from band fragments; batched `BlockReduction`, `Banded`, small dense block LU; equilibration; acceptance → fault. Linearized `Theta`, `IMEXEuler`, `implicit_after`; fixed-dt Rosenbrock (one W per step). Factorization reuse per stage (D198). | **The storm runs fully lowered.** Also any Rosenbrock chemistry at fixed dt. |
| **M4** | EarthSciIntegrator | Newton / Picard / PTC `while_` (SDIRK, ESDIRK, converged θ, `solve` nodes with bounds); global adaptive control with accept/reject. | Stiff chemistry and adaptive explicit leaves; MOSAIC-style `solve` nodes. |
| **M5** | Both | Per-cell `dt_scope` lane pools (U19, U13 §5); `subcycle` / `every`; switching surfaces with location as `while_`; executable caching. | Everything else the run config can express. |

Suggested order: M0 → M1 → M3's solver primitives (testable on their own against `linalg.rs`) → M2 → M3's node integration. The storm can run partly lowered after M2 and fully after M3.

## 8. Expected performance

**Current XLA build: 1192 ms/step** (600 steps, 715 s; WRF 152 ms/step, 91 s).

| Component now | ms/step | Under whole-step | Estimate after | Basis |
|---|---|---|---|---|
| Integrator host overhead | 345 | Gone except output (6.7 MB host copy every 25 steps) | ≈ 1–5 | Task A buckets: copies, allocation and page faults have no equivalent; the stage algebra moves into XLA (below) |
| Document time outside XLA (host↔PjRt copies, marshalling) | ≈ 115–190 | Gone | ≈ 0 | Task A: gap between `ESI_PROFILE` and `XLA_PROFILE` totals |
| XLA execution, in-run | 563 | Runs at stand-alone speed (no host work evicting the cache between calls) | ≈ 426 | Task B: sum of stand-alone times on real inputs |
| …after A1 (axis order) | — | — | −110 to −130 | Task B transpose-removed timings |
| …after cumulative scans | — | — | −100 to −150 | Task B rank-4 shares |
| Linear solve in XLA | (in the 345) | Batched straight-line elimination, vectorized over 1600 columns; equilibration fused | +15 to +40 (per-substep J); +5 to +15 (per-stage J) | Host factor + solve is 56 ms/step without equilibration, at about 55 ns per unknown, scalar-ish. Lane-vectorized f64 at AVX-512 should be 2–4× faster. Not measured. |
| Stage algebra (axpys, slow-only update, averages) | (in the 345) | Fused by XLA into neighbouring fusions | +10 to +20 | About 13 passes over ≤ 6.7 MB at ~10 GB/s |
| Piecewise assembly (`pad` + DUS → `concatenate`) | — | — | −40 to −60 | Task B |

**Result.** Roughly **426 − 120 − 125 + 25 + 15 − 50 ≈ 170–250 ms/step**, about **1.1–1.6× WRF's 152 ms/step**. The estimates are not additive with certainty: A1 and the scans act on overlapping modules, and none of the whole-step entries is measured yet.

**What would remain vs WRF:**
- **Microphysics.** `mp_call` is compute-bound: about 2,700 element-ops per cell with both branches evaluated, and scalar libm `pow` about 10% of samples. That is about 51 ms after A1, against WRF's WSM6 at a fraction of its 152 ms step. It is the biggest single item left, and it is a document/emitter question (branch-heavy pointwise code; a vectorized `pow`), not an integrator one.
- **Sedimentation's data-dependent overlap and ray's `Count`.** Follow-ups noted in the scans task: an ESD rule-level change.
- **Fusion across documents.** In one program XLA *can* fuse the slow tendency into the stage update, or a held value into its consumer. Treat this as upside, not a plan.

**First checkpoint to validate these numbers:** M2 on the storm with the θ-step as an `XlaNode`. It measures driver, loop and resident-state overhead before the solver work in M3.

## 9. Risks

- **Porting the kernels to `Exec` is the largest piece of work, and the split node carries many D-numbered rules.** Mitigation: port method by method, keep the host backend as the reference, and require bitwise primitive tests.
- **Compile time** if stages are unrolled (§5). Mitigation: the `while_` forms, and a module-size threshold.
- **In-place carries.** XLA buffer assignment may copy carried state in loops. Mitigation: structure the carries carefully, and add the HLO check in M2's acceptance.
- **FMA contraction or reduction order** breaks bitwise agreement with the host. Mitigation: verify flags; fall back to bounded agreement, which architecture §7.8 already accepts.
- **xla-rs gaps.** There is no `call`, so fragments are inlined and module size depends on loop structure. Executable serialization may be missing. `xla_extension` 0.10 is fixed by the crate.
- **Faults that are frequent instead of rare** (e.g. an LU acceptance that fails every few steps) would make host replay the common path. Mitigation: measure the rates in M3; if needed, lower the pivoted dense fallback as a `conditional`.
- **Mixed plans' boundary copies** limit the gain until enough of a plan lowers. That is a reason to keep A2's binding type and to do I2 later.
- **Debuggability:** one opaque program per K steps. Mitigation: `backend: host` stays first-class, and the fault vector carries the step index and site.

## 10. Where the specification differs

*Added when the note was brought into the repository (2026-12-24).* [`../spec/device.md`](../spec/device.md) takes from this note the fragment as the only way a document enters the program, the resident state, the run of steps per call, the static fault reporting, the loop rules and the validation ladder. It differs in these places:

| This note | The specification |
|---|---|
| Rare branches (the pivoted LU fallback, the later rungs of the `recover` ladder) are left to a host replay (§2.3, §2.4, §3.1, §3.2). | A runtime without a host stepper has every recovery the specification defines inside the program. Replay on a host stepper is an alternative for a runtime that has one (spec/device.md §8). |
| Parts of a schedule that cannot be lowered run on the host between lowered parts (`XlaNode`, §3.2). | Nothing crosses between host and device except at stops, so a device stepper runs the whole schedule or refuses it (spec/device.md §2, §3). |
| The error norm is a fixed balanced tree (§2.4, §2.5). | A fixed order that depends only on the number of terms; which one is the runtime's choice (spec/device.md §6). |
| Bitwise agreement with the host is the aim wherever the arithmetic order can be kept, and unrolled and looped stages agree bitwise (§5, §6). | Bitwise only run to run and across a restart; everything else agrees to tolerance. A configuration that matches the host bit for bit is optional (spec/device.md §6.3, §15). |
| The adjoint, the tape, switching surfaces and lane pools stay on the host at first (§3.1). | They are in the chapter's scope: a runtime without a host stepper runs them on the device (spec/device.md §7, §9, §10). |
| A `backend: "host"` stepper stays available for profiling and bisecting (§2.7). | A runtime whose only stepper is a device stepper accepts both values and runs that stepper (spec/device.md §14). |
