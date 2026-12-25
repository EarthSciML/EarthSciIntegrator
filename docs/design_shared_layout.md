# Design: one shared state layout (plan item 3)

**Status:** design note, written 2026-12-07 for the Rust runtime and EarthSciAST's Rust binding, before any of it was implemented, and kept as written apart from file locations. It is the companion of [`design_whole_step_xla.md`](design_whole_step_xla.md). The normative text for a device stepper is [`../spec/device.md`](../spec/device.md), which holds wherever the two differ.

The measurements and estimates below are the design's own, as of its date: one 40 × 40 × 40 thunderstorm run (EqWeFiC, "the storm") on one CPU core. They explain the design's choices and are not claims about the current code.

Basis:
- Code read: EarthSciAST `04833b86b` and EarthSciIntegrator `fc3b6085`.
- Evidence: "task A", a profile of the integrator's host overhead on the storm, and "task B", a study of the storm's XLA programs. Neither is in this repository.

## 0. What happens today

The integrator calls `PlannedOperator::rhs(out, u, p, t)` with `u` in a leaf's state. Each call passes over the data six or seven times. Every step below is a full pass over the data it names.

| # | Where | What it does |
|---|---|---|
| 1 | `LeafSpec::bound` (`leaf.rs:539`) | Once per invocation, copies the whole model state (840k values, 6.7 MB) into `BoundWork.state` as the "background". |
| 2 | `Bound::in_model` | `put_runs` writes the leaf's state into that model-state copy, and zeroes and widens `out` to model size. |
| 3 | `Program::eval_packed` (`numeric.rs:986`) | Copies the canonical blocks into the program's own `u` (`read_map`), with a bitwise `memcmp` to decide whether a cached result can be reused. |
| 4 | `XlaRhs::eval` (`range/xla.rs:178`) | Copies every input block into a new PjRt buffer with `buffer_from_host_buffer`. The xla-rs shim uses `kImmutableOnlyDuringCall`, so this is always a copy. |
| 5 | Inside XLA (`xla_emit.rs:1103` and `3053`) | `state_view` reshapes each column-major block to reversed dimensions and then transposes it. `assemble_du` transposes each output block back. These are physical strided copies, and they also stop XLA vectorising the fusions that consume them. |
| 6 | `XlaRhs::eval` | Copies the result back to `ws.out`, then into the program's `du` (writing only the rows the program writes, via `keep_unwritten`). |
| 7 | Callback | Adds the program's `du` into the model-state `out` at `rhs_writes`. `take_runs` then copies it back to the leaf's `out`, and `rhs_part` adds the frozen sum and the stage constant. |

Ordering is not the problem. Every layer already agrees on the order inside each variable:
- the integrator's canonical DOF order (`Dofs::from_shapes`, `numeric.rs:251`);
- EarthSciAST's program layout (`state_layout`, flat column-major blocks);
- the native tape (`StateRef.flat_offset`, column-major).

The only differences are **where each variable's block starts, and in which buffer**. XLA is the exception: it relabels the blocks as row-major arrays.

## 1. Who owns the layout

**The integrator owns it.** The canonical order (operator-interface.md §8.2: names sorted by code point, each array column-major) stays exactly as specified. It is not reordered, so no spec change is needed.

The new piece is a **binding**, a per-variable address map that the integrator gives EarthSciAST when it builds each program:

```
StateBinding {
  slots: Vec<SlotSpec>,                 // named buffers the program reads, by index
  vars:  Map<name, (slot, offset)>      // where variable `name`'s column-major block starts
  out:   Map<name, (slot, offset)>      // where each written variable's du block goes
}
```

Within each block, column-major order and contiguity are fixed. The binding is only offset and slot, with strides implied. That covers every layout the integrator uses today. A strided entry (an arbitrary stride per axis) is kept for later, partial-variable cases.

**When it is decided:** at plan and program-build time, in `Program::from_program`, which already computes `map` from `dofs` (`numeric.rs:608`). The slots are fixed per program. Which actual memory a slot points to is chosen per call: that is a pointer swap, not a copy.

The integrator needs three standard slots:

| Slot | Holds | Notes |
|---|---|---|
| 0 `model` | The canonical model state | Background values plus everything not advanced. |
| 1 `leaf` | A leaf's state register | The leaf's state vector, which per §8.2 is already its variables, whole, in canonical order. Each variable's offset inside it is fixed. |
| 2 `extra` | States outside the DOF order | Held, shifted and observed-probe states (today's `eval_with_extra`). |

Each variable is bound to exactly one slot. A variable the leaf writes is read from `leaf`; every other state is read from `model`. Building one program per (document, leaf) pair is acceptable, because programs are cheap to clone and compile once.

If the same document is used by two leaves with different slot assignments, it gets two bindings. With the native tape that is two relocation tables on one tape. With XLA, the emitted parameter list differs, so it is two executables. That is acceptable: the counts are small and XLA compiles at load time.

## 2. The new compile-time interface (EarthSciAST)

### 2.1 API

```rust
RhsProgram::bind(&self, b: &StateBinding) -> Result<BoundProgram, SimulateError>

BoundProgram::eval(
    &self,
    slots: &[&[f64]],             // one per SlotSpec; length checked
    p: &[f64], t: f64, forcing: &ForcingSet,
    out: &mut [f64],              // the leaf's out (or a model-sized one), addressed by b.out
    mode: OutMode,                // Assign | Accumulate
    ws: &mut RhsWorkspace,
) -> Result<(), RhsError>
```

- **Compatibility:** `eval_into` stays. It becomes `bind(identity)` over a single slot holding `u ++ aux`, so every existing caller, conformance test and tile or lane path keeps working.
- **`state_reads`:** generalises to "which (slot, range) pairs are read". With the binding in place nothing is copied anyway, so it remains only to tell the caller what may be left stale.
- **`OutMode::Accumulate`** gives the `+=` that the Operator trait requires (operator-interface.md §3: operators accumulate into `out`). That removes copy 7 and the separate zeroing.

### 2.2 Native tape

The tape already reads state through `StateRef.flat_offset` (`tape/ir.rs:3002`; reroll and lower take it from there). Binding a program means:

- Rewrite each state load as `(slot, offset + col-major index)`. The tape context holds a small array of base pointers, set per call. No tape instruction changes shape.
- Do the same for `DyWrite` targets (`tape/ir.rs:3008`), with an accumulate flag at the final store.
- A tape lowered with a single slot and identity offsets is bitwise the current behaviour. That is the conformance check.

### 2.3 Interpreter

The interpreter is the reference path, so it gets compatibility only: `bind` packs the slots into its own scratch (today's copy) and unpacks with the same `OutMode`. No speed is promised.

### 2.4 XLA: emit in the integrator's axis order

This is the transpose fix from task B, and it is independent of the binding. It can land first.

- A column-major array with extents `(n1, …, nk)` is, byte for byte, a row-major XLA array of shape `(nk, …, n1)`. The emitter should therefore represent every tape array with its **axes reversed**. Tape axis `a` maps to XLA dimension `rank-1-a` everywhere: slices, pads, broadcasts (`broadcast_in_dim` dims), reduces, dots (contracting and batch dims), iota dimension, concatenate dim, gather and scatter dimension numbers, reverse, transpose permutations, and scan or while carry shapes.
- Doing this in one central helper (`Emitter::xdim(rank, a)`) and routing every dimension argument through it keeps the change mechanical and auditable.
- `state_view` then becomes `slice → reshape(rev shape)`, which is a bitcast. `assemble_du` becomes `reshape → concat` with no transpose.
- **Forcing:** forcing loads in `load_forcing_slot` are packed row-major or column-major today. Pack them column-major too, so they are also bitcasts.
- **Alternative considered:** setting non-default layouts (`minor_to_major`) on parameters and letting XLA's layout assignment propagate them. xla-rs 0.5.5 exposes no shape-with-layout on `parameter`, and layout assignment is free to put transposes back. Axis reversal is under our control, so it is preferred.
- **Evidence (task B):** replacing the transposes with plain reshapes timed mp_call 76→51 ms, dyn_slow 18.1→12.7 ms, moist/held 4.5→3.0 ms and ac_uv/rhs 3.4→2.4 ms. Estimated at 110–130 ms per step.

### 2.5 XLA: inputs and outputs without host copies

There are two options. The binding API serves both.

**(a) Zero-copy host buffers (recommended next).**
- PjRt's CPU client can alias caller memory when a buffer is made with `HostBufferSemantics::kImmutableZeroCopy`. The xla-rs C++ shim (`xla_rs/xla_rs.cc:178` in xla 0.5.5) hard-codes `kImmutableOnlyDuringCall`, so this needs a patched xla-rs: a fork, or a `[patch]` vendored crate, with a `buffer_from_host_buffer_zero_copy` entry point.
- **Alignment:** XLA aliases only if the pointer meets the CPU client's minimum alignment. That is `cpu_function_runtime::MinAlign()`, believed to be 64 bytes in xla_extension 0.10, and must be verified. Otherwise it silently copies. The integrator's slot buffers (model state, leaf registers, extra) must therefore come from an aligned allocator, and each variable's offset should be padded to the alignment when XLA reads the slot per variable.
- **Simpler alternative:** pass each slot as **one** whole-slot parameter and slice inside XLA. Then only the slot base needs alignment, and the slice is free in a fusion. This also keeps the parameter count small, which matters for later whole-step compilation (§5).
- **Lifetime:** the host memory must not change until XLA calls `on_done_with_host_buffer`. `execute_b` here is synchronous, and the buffer is dropped before `eval` returns. On the single thread that runs the call, the rule is: do not write a slot while a call that reads it is running. That holds trivially today. The workspace should still `debug_assert` that the slots handed to it are not the `out` slice when the mode is Accumulate.
- **Output:** XLA allocates the result buffer, and one copy of **only the written rows** back into `out` remains (with `+=` for Accumulate). The output equals the operator's writes, a fraction of the state, so this is the cheap direction.
- **Output aliasing, not done here:** removing that copy would need input-output aliasing (`SetUpAlias`) with a donated, zero-copy, mutable buffer. PjRt CPU support for donating externally owned memory is uncertain in 0.10. It is deferred because the gain is small.

**(b) XLA-resident state.** The integrator keeps its registers as PjRt buffers and never reads them on the host. On CPU that is the same memory as (a), but it moves ownership to XLA, which only pays once the stepper's own arithmetic also runs in XLA. That is §5's whole-step program. It is not recommended as a per-document step.

Either way, the per-call cost `CopyFromHostBuffer` (task A: 30–60 ms/step of document time outside XLA) goes away. The bitwise `memcmp` cache check also goes, replaced by §3.4.

## 3. Leaves, Jacobians and the split stepper

### 3.1 Leaves that write part of the state

The leaf's state vector is already the concatenation of its variables in canonical order. So with slot `leaf` bound to the solver's own stage vector, the program reads the leaf's variables straight from the solver's vectors (`y`, stage `Y_i`, `unew`) and everything else from `model`.

Consequences:
- `BoundWork.state`, the background copy in `bound()`, goes away; the background is just the model buffer itself.
- `put_runs` and `take_runs` in `in_model` go away.
- `BoundWork.out` goes away. With `OutMode::Accumulate` and an `out` binding at leaf offsets, the program adds straight into the leaf's `out`.
- `vjp_u` and its other `u`-shaped arguments (`args`) bind the same way, as one more slot.
- `gather` and `scatter` remain only at invocation boundaries: the leaf takes its start state from the model buffer and writes the accepted result back. That is one leaf-sized copy each way per invocation, and it is needed anyway because the model buffer must not change mid-step.

**Requirement on the model buffer:** it must be constant for the length of an invocation. Today the copy in `bound()` guarantees that. With no copy, the caller must not write `model` while a leaf invocation is in flight. Sequential splitting already satisfies this. Concurrent leaves (scope or shard units over disjoint DOFs) read `model` and write only their own registers, so they satisfy it too. The `accept` path writes back after the invocation ends.

**Leaves that write part of a variable** (a sub-block of a variable, a `domain` subset) cannot have a contiguous per-variable block in the leaf register. Two choices, decided per leaf when it is built:
- Keep today's gather/scatter path for that leaf (the compatibility binding).
- Or give the register the **whole** variable block, with the unwritten cells copied in once per invocation. They are leaf constants, so this costs nothing per call.

The first is the safe default. The second is an optimisation, applied when the written fraction is large.

### 3.2 Jacobian assembly

`PlannedOperator::assemble` and `jac_column` and `jac_reduced` evaluate Jacobian documents at `model_u` (`lift_jac`, `leaf.rs:2114`). They take the same binding, so `put_runs(w.state)` in `lift_jac` disappears. Band-point scattering into `MatrixStorage` (banded, interleaved `BlockLu`) is the solver's own storage. It stays a pack step and is not a state copy; task A counted it at about 20 ms/step, under "Jacobian assembly".

### 3.3 The split stepper's stage registers

`step_stages` (`split.rs:309`) keeps the following, preallocated once in the node's persistent workspace (that is item 1; this design assumes it):

| Register | Role |
|---|---|
| `yn` | Step start |
| `ystar` | Stage predictor |
| `y` | Substep state |
| `r` | Slow tendency |

With bindings:
- The slow leaf's evaluation at `ystar` binds `model = ystar` directly. Its `out` is `r` at model offsets in Accumulate mode, after `r` is zeroed once. That removes the `rs` temporary and the scatter loop in `split.rs` around line 445.
- Each fast leaf binds `model = y` and `leaf` = its register. The `stage_constant` addition in `rhs_part` (`slow[m]`) becomes one more program input, or stays a leaf-sized add.
- Registers can be restricted to the DOFs a phase touches. `y` needs only the fast DOFs plus whatever fast operators read; `yn` is still needed for the restart. That is item 1's scope; the binding just removes the need for whole-state registers to exist for addressing reasons.

### 3.4 The result cache

`eval_packed` skips evaluating when `(u, p, t, forcing epoch)` is bitwise unchanged; task A measured that check at 7 ms/step. Without copying, there is nothing to compare against cheaply. Replace it with **generation counters**: each slot buffer carries a `u64` generation that the integrator bumps whenever it writes the buffer (stage combine, accept, solve update). The program caches `(slot generations, p epoch, t bits, forcing epoch)`. That gives the same reuse with O(1) checking. The integrator writes each buffer in a handful of places, which is what makes this tractable.

## 4. Migration: PRs in order

Each PR is independently mergeable, keeps all existing interfaces, and is verified by the workspace tests plus the storm's 2-hour WRF comparison.

| # | Repo | PR | Depends on |
|---|---|---|---|
| A1 | EarthSciAST | **XLA axis reversal** (§2.4): emit every array with reversed axes; `state_view` and `assemble_du` become bitcasts; forcing packed column-major. Internal to the emitter; no API change. Biggest single gain. | — |
| I1 | EarthSciIntegrator | **Persistent workspaces** (item 1, in flight separately): no allocations in the step loop, preallocated split registers. | — |
| A2 | EarthSciAST | **`StateBinding` / `BoundProgram`** (§2.1–2.3): native tape relocation, interpreter compatibility, XLA per-slot parameters (whole-slot parameter plus internal slices), `OutMode::Accumulate`, slot-generation cache API. `eval_into` reimplemented on top. Spec: API_SPEC §5.8 addition. | A1 (for XLA emitter context only) |
| I2 | EarthSciIntegrator | **Programs bound to canonical slots** (§1, §3.1–3.2): `Program::from_program` builds bindings; `Bound` drops `state`/`out`/`args` copies; `lift_jac` reads `model` directly; generation counters replace `memcmp`. Gated by the leaf kind (partial-variable leaves keep the old path). | A2, I1 |
| I3 | EarthSciIntegrator | **Split stepper on bindings** (§3.3): slow `out` straight into `r`, fast leaves bound to `y`. | I2 |
| X1 | xla-rs fork + EarthSciAST | **Zero-copy inputs** (§2.5a): patched shim with `kImmutableZeroCopy`, an aligned allocator in the integrator's slot buffers, and an alignment check with a counted fallback. | A2, I2 |

A1 and I1 can run in parallel now. A2 is the API PR and should be reviewed before I2 starts. X1 is last because it needs a forked dependency, and A2 plus I2 already remove every copy except the host→PjRt one.

## 5. Keeping whole-step XLA compilation open

The design keeps documents as **pure functions of named slots at fixed offsets**: `(slots…, p, t, forcing) → du at out offsets`. That is the form a whole-step compiler needs:
- Each document's emitted computation can be called as an XLA sub-computation (`call`) on slices of the same flat canonical arrays. No layout conversion is needed between documents, because they all share the integrator's layout (A1 plus the binding).
- The step's registers (`yn`, `ystar`, `y`, `r`, leaf stage vectors) become XLA values instead of slots. The binding already names which register each document reads, so the whole-step emitter can be generated from the same binding tables the host stepper uses.
- Accumulate mode is expressible functionally (`out' = out + du`), so nothing depends on host-side in-place mutation.

Decisions avoided because they would make it harder:
- No host pointers baked into compiled code.
- No reliance on PjRt donation semantics as the only path.
- No reordering of the canonical order, which output, conformance and the spec rely on.

## 6. Savings and risks

### 6.1 Estimated savings per step

Run: storm, 600 steps of 12 s, one core.

| Source | ms/step | Evidence |
|---|---|---|
| XLA transposes (A1) | 110–130 | Task B: transpose-removed executables timed standalone on real inputs (values wrong, timings representative). |
| Leaf copies: `bound` 25, `in_model`/`rhs_part` 20, `lag`/`freeze` 15, `lift_jac` 5, `accept` 4, gather 16, `memcmp` 7 (I2, I3) | ~90 | Task A: LBR-callchain bucketing; caller split of `memcpy`/`memset`. |
| Host→PjRt copies (X1) | 30–60 | Task A: gap between `ESI_PROFILE` and `XLA_PROFILE` totals, mostly `CopyFromHostBuffer`. |
| Partial recovery of XLA's 1.3× in-run slowdown (cache eviction by host copies) | not counted | Task B: in-run 563 vs standalone ~426 ms/step. |

**Total:** about 230–280 ms/step of 1192, or 140–170 s of the 715 s run. Some of it overlaps with item 1, which removes the split stepper's clones (22 ms) and page faults (34 ms). These estimates have not been verified.

### 6.2 Risks

- **A1 touches every dimension argument in the emitter.** A missed one is a wrong answer, not a crash. Mitigation: the central helper, the existing `xla_template_tests`, and a bitwise comparison of XLA and native over the conformance suite plus the storm (they already agree to 1e-5 at 1 h).
- **Aliasing and mutation hazards** (§3.1, §2.5a). Without the defensive copy, an integrator bug that writes `model` mid-invocation silently changes results. Mitigation: a debug-build generation check, so a slot's generation must not move during a call or an invocation.
- **f32 ingress.** A program with binary32 slots must round on ingress (`InputPrecisions::rounded`). Bound programs with any f32 slot keep a rounding copy, the current behaviour. That is correct, just not zero-copy.
- **Tiles, lanes, MPI and scope units** use their own layouts (`tile`, `lanes`, `scope.rs`). They stay on the compatibility path. A binding is per program, so they can migrate later.
- **Executable count.** One XLA executable per (document, binding) pair could double compiles where a document serves two leaves. Load time today is 42 s, and the growth is bounded by the leaf count.
- **xla-rs fork (X1).** A maintained patch on a third-party crate. Mitigation: keep it minimal (one shim function), and send it upstream.
- **Partial-variable leaves** keep gather/scatter. If a model is dominated by them, the gain is smaller. The thunderstorm's leaves write whole variables; ac_mtwp writes Th, W, mu and ph whole (task A).
