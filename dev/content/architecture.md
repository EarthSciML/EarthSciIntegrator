---
title: "EarthSciIntegrator architecture (draft v0.3, 2026-10-14)"
weight: 10
---

**Status:** second draft, after the 2026-10-14 review (reuse audit of the sibling repos and the Julia/Rust ecosystems; decisions D31–D38). Decisions D1–D38 and their tradeoff analyses are in [`decisions.md`](/decisions/); the capability survey, including the verified library inventory (§6 there), is in [`survey.md`](/survey/); upstream RFC drafts are in [`rfcs/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/docs/rfcs).

## 0. Scope

**Goal.** One integrator library that runs the full 3-D `.esm` models: reseact (CTM), eqice (PISM) and EqWeFiC (WRF, WRF-Chem, fire). It must support:
- explicit, implicit, IMEX, legacy fixed-step and split-explicit schemes;
- nested nonlinear solves and index-1 DAEs;
- per-locality partitioning over threads and MPI;
- full-simulation discrete adjoints with respect to parameters, initial state, gridded fields and forcing.

It is specified once and implemented natively in Julia and in Rust (D1).

**Not in v1:**
- GPU in Rust (Julia has an XLA GPU path in v1, §7.8; D15);
- PETSc (D12);
- continuous adjoints (D4);
- continuous root-finding events (§9);
- multi-domain nesting (not planned for now; D23);
- BDF, and ARK methods other than `IMEXEuler` (D35);
- BDF for index-1 DAEs (D122: DAEs are integrated with stiffly accurate Rosenbrock and ESDIRK methods from M4b);
- forward sensitivities in Rust (Julia has them, D36);
- Python, which comes later as a third native implementation (D1).

**Relationship to DifferentialEquations.jl.** Borrowed: the problem / algorithm / solve separation; tableau-generic method families; the `init` / `step!` / `solve!` integrator interface; PI controllers; callbacks; retcodes; `remake`. In Julia this is more than inspiration: the implementation speaks SciMLBase (D33), events are DiffEqCallbacks, Krylov is Krylov.jl and nonlinear solves are NonlinearSolve.jl (D32), and the tableau coefficients and controller constants are OrdinaryDiffEq's own (D31). What is written in-house, and why, is D31.

**What we do differently:**
- structure-aware linear algebra by default, never a dense Jacobian;
- operator splitting as a first-class schedule tree whose callbacks and tolerances actually propagate;
- discrete adjoints of the step sequence actually realized;
- partitioning owned by the integrator.

## 1. Glossary

| Term | Meaning |
|---|---|
| **operator** | A named group of additive RHS terms, or an algebraic residual, map, step limit or condition, built by the planner from the flattened AST. |
| **leaf** | A schedule node that advances one or more operators with one algorithm. |
| **macro step** | One step of the outermost schedule, `[t, t+Δ]`. |
| **locality** | Which cells an operator reads relative to the cell it writes: `pointwise`, `column`, `stencil(r)` or `global`. |
| **rank / tile / shard** | The partition hierarchy: an MPI process, a geographic sub-block with halos (thread level), and a set of cells integrated together by a pointwise or column leaf. |
| **lane** | One cell (or column) slot in a shard's struct-of-arrays buffer. Batched kernels vectorize across lanes. |
| **epoch** | An interval over which forcing buffers are constant, bounded by provider refresh times. |
| **tape** | The record of a forward run that the adjoint replays: accepted `(t, dt)` per leaf per shard, discrete decisions, epochs. |
| **plan** | The planner's output artifact: a resolved run config plus derived `.esm` documents. |

## 2. Layers

```
 model.esm ──(EarthSciAST flatten, with per-term provenance)──► flattened AST
     │ solver: {"external": "model.run.json"}
     ▼
 run config ──────────────────────────────────────────────┐
                                                          ▼
 ┌──────────────────────────── PLANNER (Julia | Rust) ──────────────────────────┐
 │ operators ← provenance + selectors   locality ← offset analysis              │
 │ structure ← EarthSciASTDiff bands    strategy ← rules (§3.5) where "auto"    │
 │ derived docs: per-operator RHS, J/VJP/HVP band models, residuals, maps,      │
 │               limits, conditions     partition plan                          │
 └───────────────────────────────┬──────────────────────────────────────────────┘
                                 ▼  plan.json + derived/*.esm   ◄── conformance goldens
 ┌──────────────────────────── RUNTIME (Julia | Rust) ──────────────────────────┐
 │ Kernels      native CPU (Julia f!, Rust tape) · XLA programs on GPU (Julia)   │
 │ Partition    rank → tile → shard; halo exchange; executors (threads, MPI)    │
 │ Schedule     interpreter for combinators (§4)                                │
 │ Methods      ERK/SSP · Rosenbrock · SDIRK/ESDIRK · IMEXEuler · legacy        │
 │ Solvers      batched block LU · column banded · Krylov+bjacobi/ASM · Newton  │
 │ Control      PI/PID · step limits · tstops · domain checks · retcodes        │
 │ Events       preset/periodic/condition · maps · forcing epochs · callbacks   │
 │ Adjoint      tape · checkpoints · method-level adjoint steps · IFT           │
 │ I/O          EarthSciIO sinks · restart                                      │
 └──────────────────────────────────────────────────────────────────────────────┘
```

The planner and the runtime are separate on purpose:
- The plan is an inspectable, editable, cacheable artifact.
- It is the seam where the Julia and Rust implementations are checked against each other (D8).
- A user can pin a plan, overriding inference, by pointing `solver.external` at a resolved run config.

## 3. Planner

### 3.1 Inputs

- **The flattened AST from EarthSciAST,** with:
  - per-term provenance (upstream ask U2);
  - variable classification (`ode_states`, `observed_unknowns`, `algebraic_unknowns`);
  - parameter classes and the cadence partition (CONST / DISCRETE / CONTINUOUS);
  - events and parameter `update` rules, returned as structured objects by U6's strip mode, not refused; algebraic equations, which the planner reads from the flattened model and writes into residual documents itself (D121).
- **The run config** (§4), which may leave any choice as `"auto"`.
- **Precedence.** The run config's `model` key is authoritative for a run. If the `.esm` also carries `solver.external`, the two must point at each other, or the planner refuses. The planner never writes `solver.external` into derived documents. Solver hints on mounted component files are dropped at assembly (U01), so the run config restates any per-component tolerances.

### 3.2 Passes

1. **Operator formation.**
   - Split each `D(x,t)` right-hand side into additive terms; the EarthSciASTSplitter algorithm, generalized.
   - Assign each term to an operator by provenance (component path) and the run config's selectors.
   - Unselected terms fall into default operators grouped by locality.
   - Provenance (U2) separates `operator_compose` contributions; reseact has three. Where a model instead sums its physics tendencies in observeds of one assembly component (EqWeFiC's `moist_theta_tendency.esm` and a linear factor), the planner inlines those observeds, distributes the factor, and assigns each term to the component that owns the namespaced variable it reads. The `components` selector uses that rule.
   - Algebraic equations become `algebraic` operators, whose residuals each solving node pairs with its unknowns by structural matching (D120, spec/plan.md §5.9). Event conditions, affects and step maps become `condition` and `map` operators. Run-config step-limit expressions become `limit` operators.
   - **Parameter `update` rules** (esm ≥ 1.0 replaced parameter-writing events with them) become `condition`/`map` operators acting on parameters. `schedule` and `data` rules map to tstops and forcing epochs. `crossing` rules are refused in v1 (D22).
2. **Locality analysis.** For every state read in a term, find its index offset relative to the written cell:
   - all offsets zero → `pointwise`;
   - nonzero only on the vertical axis → `column`;
   - bounded horizontal offsets → `stencil(r)`, with radius per axis;
   - an unbounded horizontal `faq` contraction, or a global map → `global`.

   Column contractions such as reseact's PBL mean are `column`, not `pointwise`. That fixes the `contracts_space` special case in reseact's `split_common.jl`.

   Two refinements:
   - **The radius is the maximum over all `makearray` regions,** per axis and per direction. PPM reaches 3 cells upwind and 2 downwind; its mono flux form reaches 3 each side.
   - **Periodic wraps count as small reach across the seam.** EarthSciDiscretizations' periodic rules wrap by explicit index arithmetic in boundary slabs (cell 1 reads `f[NLON-1]`), which a naive offset analysis would classify as `global`.
3. **DOF sets.** Each operator records the variables it writes and reads, so its kernel outputs only its own rows. This removes the Splitter's full-length parts.
4. **Structure.** Run EarthSciASTDiff on each operator to get its Jacobian bands. From the bands, derive:
   - the block pattern per cell (n×n, plus sparsity and a Markowitz LU plan: EarthSciASTDiff's `BlockDiagonalPlan`, `markowitz_ordering` and `lu_fill`, reused as is);
   - column bandwidth, or `column_block` (dense within a column) for column contractions and sweeps, a structure class U9 adds;
   - the stencil footprint, **derived from the band entries directly**, not from `detect_structure`: that function returns `:general` for any literal column index, so every periodic-wrap stencil would classify as general (`structure.jl:21`, `:62-63`);
   - a Gershgorin spectral-radius bound, as an expression usable as a step limit.
5. **Strategy inference** (§3.5), only where the run config says `"auto"`. Stiffness is classed first from structure and hints (`reaction_systems`, `solver.stiffness`); the Gershgorin bound is evaluated at the same sampled non-default states pass 8 uses, never at the default initial condition alone (a night-time chemistry IC would misclassify).
6. **Derived documents**, one `.esm` per artifact:
   - per-operator RHS;
   - Jacobian band model. It also serves `Jᵀ·λ` by transposing at assembly, except for recurrence and scan operators: there a transpose costs O(N²) per line against O(N·L) for a reverse sweep, so the planner emits a dedicated VJP model (U9);
   - second-order band models for Rosenbrock adjoints: `∇_u`, `∇_p` and `∇_F` of the contraction `μᵀJ(u)w`, plus `∂f_t/∂u` where a method uses `f_t` (U8);
   - ∂f/∂p (including array parameters) and ∂f/∂(forcing) band models (U7);
   - algebraic residual models: a document in which each paired unknown's time derivative is its residual, rhs − lhs, the pseudo-time flow of D95, so its Jacobian document is EarthSciASTDiff's as for any right-hand side (D121);
   - map, limit and condition models.

   RHS, residual and band models compile with the stock EarthSciAST compiler: a residual document is a right-hand-side document (D121), and every derived document declares the solved algebraic unknowns as states. Map and limit documents are built the same way (D132, spec/plan.md §6.8): each holds the observeds it evaluates as states whose right-hand side is the observed, so they too compile with the stock compiler. Condition models still need U6's standalone kernels (EarthSciAST#700, released in 0.15.0).
7. **Partition plan.** Rank and tile decomposition, halo widths per operator (the radius from pass 2), and shard sizing for pointwise and column leaves. The output stores' shard shape is an input: rank block boundaries fall on multiples of the output shard length, so ranks can write concurrently without locks (U12).
8. **Validation and emission.** Checks:
   - Σ (operator RHS) = flat RHS, compared structurally: every term of the flattened model in exactly one operator's right-hand-side document, and every observed, declaration and initial condition the documents carry the model's (spec/plan.md §8.1; D91 replaced the comparison of evaluations at sampled states, which needed a whole-model build);
   - with the planner option `validate: "full"` only (D188; production planning makes the two structural checks), **every** operator's band models against an independent derivative at sampled non-default states (reseact: "never FD-validate at the default IC"). The check was mandatory until D188, since EarthSciASTDiff's inliner has two paths that are silently wrong, found by reading (a contracting observed loses its Σ; a faq-defined observed is treated as a state). The oracle is ForwardDiff on EarthSciAST's Dual-transparent `f!` in Julia, its columns grouped by the colouring of the band pattern that Rust's differences also use (D91), which avoids reseact's "no good FD step across thirty orders of magnitude" problem; the Rust planner, which has no automatic differentiation, checks against central finite differences with steps scaled per state component, at a looser tolerance, and in the conformance suite additionally compares its assembled values to the Julia planner's values at the same states, which keeps the exact cross-language check (spec/plan.md §8.2, D76). No reusable tool for this exists today: reseact's `validate_plan` checks gather plans against index maps, and EarthSciASTDiff's oracle lives only in its tests. D188 made it opt-in after the finite differences refused right bands of MOSAIC's rough residuals and took more than an hour on one column: the bands are EarthSciASTDiff's, with reference tests in three languages, and the planner fixtures are still planned with the check, and their band values compared with ForwardDiff's, in both planners' CI;
   - a non-empty plan is required, because reseact's band model once went silently empty.

   Then write `plan.json` (canonical JSON) and `derived/*.esm`.

### 3.3 Determinism of the plan

The same `.esm`, run config and planner spec version must produce byte-identical `plan.json` and derived documents in Julia and Rust. These are golden-gated, like EarthSciASTDiff's byte-identical goldens.

The same determinism within one planner is what the plan cache relies on (spec/plan.md §11, D195): a plan directory kept under a key that hashes the run config, every model document its refs reach, the caller's options and the planner's build is written again when the key comes back, instead of planning. The cache lives where the caller says (`ESI_PLAN_CACHE` or the planners' `cache` option), and entries are immutable and renamed into place, so Slurm jobs can share one.

### 3.4 Picard is a frozen-observed Jacobian

A `solve` node's `"method": {"picard": {"freeze": ["ssa.nuH"]}}` makes pass 4 treat those observeds as constants when differentiating the residual for the iteration. This is the only place freezing is written (D51). This gives PISM's Picard operator (frozen effective viscosity) as an ordinary band model, so no model-specific Picard code is needed. The adjoint still needs the full, unfrozen residual Jacobian, because the converged solution satisfies the full residual; the planner emits both band models (spec/adjoint.md §4.6, spec/plan.md §1).

### 3.5 Strategy inference rules (when "auto")

| Operator structure | Default leaf |
|---|---|
| pointwise; stiff (from `reaction_systems`, `solver.stiffness: high`, or the Gershgorin bound × Δ ≫ 1) | Rosenbrock (`Rodas4`, or `Rosenbrock23` at loose tolerance); block LU for up to 16 scalar unknowns per cell, sparse block LU above 16; per-cell dt on lane pools (D17) or global dt for mixed-shape cell blocks (D179) |
| pointwise; non-stiff | SSPRK43 / Tsit5 |
| column; Gershgorin × Δ ≫ 1 | SDIRK / ESDIRK with batched banded or block-tridiagonal solves |
| stencil | SSPRK43; step limit = the Gershgorin bound (CFL-like); global dt per leaf |
| stencil + column with stiff vertical terms | ARK IMEX: horizontal explicit, vertical implicit |
| algebraic | nested Newton–Krylov (`solve` node); bjacobi-ILU(0); warm start from the previous value |
| default composition | `sequence` in locality order stencil → column → pointwise; the `solver.splitting` hint upgrades it to Strang |

## 4. Run config and schedule language

### 4.1 Hook

The `.esm` gets `"solver": {"external": "reseact.run.json"}` (U1). The run config is JSON with its own JSON Schema, versioned independently of esm, under `spec/`.

### 4.2 Top-level keys

| Key | Contents |
|---|---|
| `esm_integrator` | spec version |
| `model` | path to the `.esm` |
| `operators` | name → selector (`components`, `variables`, `locality`, `terms`) plus `bind_dt`; `maps` entries define step maps as (target variable ← expression or observed) pairs plus a `dt` binding |
| `schedule` | combinator tree (§4.3) |
| `step` | macro-step controller: fixed `dt`, or `limits` (operator names, expressions, `{"max": …}`), `hit` (tstops sources), `resolution` |
| `partition` | ranks (grid of horizontal blocks), tiles per rank, shards per leaf |
| `precision` | precision roles per leaf (§8) |
| `adjoint` | functional, `wrt`, checkpoint policy |
| `output`, `restart` | sinks, saveat, accumulators, checkpoint cadence |

### 4.3 Combinators

| Node | Semantics on `[t, t+Δ]` |
|---|---|
| `leaf` | Advance the sum of its operators with `alg`. Adaptive substeps are allowed inside. Carries `control`, `linsolve`, `jacobian`, `domain`, `partition`, `bind_dt`. |
| `sequence` | Children in order, each over `Δ`. This is Lie–Trotter, and PISM's ordered step when children include maps and solves. |
| `strang` | `a(Δ/2) b(Δ) a(Δ/2)`, generalized symmetrically for n children. |
| `subcycle` | The child `n` times with `Δ/n`, or adaptively under its own `limits` (hydrology, fire `tbound`). |
| `every` | The child runs only when `t` crosses multiples of `period` (+ `phase`), and then advances by the time since its last firing (D48). Under adaptive macro steps the crossings are tstops; under a fixed `step.dt` the child fires on the step that contains the crossing (D50). With `hold: "tendency"`, its tendency is evaluated at the crossing and added as a constant to sibling leaves until the next crossing (WRF `radt`). |
| `coupled` | Monolithic integration of the sum of its operators (no splitting error). `imex: {explicit: [...], implicit: [...]}` selects ARK. If any algebraic operators are included, it becomes an index-1 DAE (§6.4). |
| `frozen` | An option of the `leaf`, `coupled` or `split_explicit` node it feeds, not a standalone node (D47): the listed operators' tendency is evaluated once at the start of each step of that node and held across all stages (WRF `rk_addtend_dry`). |
| `split_explicit` | WRF RK3 (Wicker–Skamarock: Δ/3, Δ/2, Δ) on `slow`, with `fast` integrated by forward–backward substeps (vertically implicit, `epssm` off-centring) inside each stage; `hold` names the observeds the fast operators take at each stage's predictor (WRF's `small_step_prep`, D176), `lag` those they take a substep late (WRF's `smdiv`) and `carry` those they take from the end of the step's previous substep (WRF's `emdiv` `mudf`, D177); `scalar` operators run once per stage after the substeps, reading the `average`d observeds at their mean over the substeps (WRF's moist scalars on `ru_m`, `ww_m`, D178), with `scalar_last` operators in their place on the last stage, reading the `step_start` observeds at the step's start state and Δ through `bind_dt` (WRF's positive-definite `advect_scalar_pd`, D181); `finish_last` operators add their increment at the last stage's predictor after its substeps (WRF's `small_step_finish` removal of the previous step's heating, D183); `implicit_after` entries apply an operator by backward Euler right after a fast operator's step in every substep and re-form named states of that operator from the damped state (WRF's `damp_opt = 3` W'' damping and φ'' back-substitution, D185); `stage_map` maps run on every stage's result (WRF's `bound_tke` after every `rk_update_scalar`, D184); `frozen_first` operators are evaluated at $y^n$ and added to the first stage’s slow tendency (WRF’s `relax_bdy_dry` on `mu_tend`, D186).; `hold_first` entries of `hold` are read as held in the first stage and as zero after (WRF’s `c1h*mu_tend` in `advance_mu_t`’s `ww`, D197). *The Rust and Julia runtimes implement the forward method (spec/methods.md §17, D175).* |
| `map` | `u ← M(u, p, t, Δ)`: calving, mask consistency, level-set reinit, iceberg removal. A model writes a map as an observed that reads `dt` (eqice `stage2/geometry.esm`), so the run config names (target ← observed) pairs and binds `dt`. Maps may also act on parameters (parameter `update` rules). |
| `solve` | Nested nonlinear solve for algebraic unknowns with everything else frozen (§6.3). |

**`bind_dt`** sets a model parameter to the step actually taken, e.g. `{"wsm6.dtcld": "leaf"}`. A `leaf` with `alg: "ForwardEuler"`, `dt: "step"` and a bound dt reproduces a legacy WRF/PISM increment *exactly*, because the `.esm` already writes these as `(x_out − x_in)/dt` tendencies.

**Step control** is `Δ = min(limits…, distance to the next tstop)`, then `hit_multiples` and a floor at `resolution`, with a deterministic reason string on ties (PISM bugs.md #11). The macro step has no error control of its own; leaves adapt inside it, and a schedule whose root is a single adaptive leaf takes that leaf's accepted steps as macro steps (D49). The full semantics are in [`../spec/run-config.md`](/spec/run-config/).

### 4.4 Examples (illustrative)

**reseact, the prototype re-hosted (M3).** `"dt_scope": "global"` gives the M3 reference trajectory, and `"cell"` (the default for pointwise leaves, D17, D97) the fast run whose time is gated (D96).

```json
{
  "esm_integrator": "0.1.0",
  "model": "reseact.esm",
  "operators": {
    "transport": {"select": {"locality": ["stencil", "column"]}},
    "chemistry": {"select": {"locality": "pointwise"}}
  },
  "schedule": {"sequence": [
    {"leaf": "transport", "alg": "SSPRK43",
     "control": {"reltol": 1e-4, "abstol": 1e-6, "dt0": 15}},
    {"leaf": "chemistry", "alg": "Rosenbrock23", "jacobian": "symbolic",
     "linsolve": {"block_lu": {"pivot": false}},
     "control": {"reltol": 1e-4, "abstol": 1e-9, "dt0": 0.5, "dt_scope": "global"},
     "domain": {"nonnegative": "all", "on_violation": "reject"}}
  ]},
  "step": {"dt": 300, "hit": ["forcing_refresh", "output"]},
  "partition": {"ranks": [1, 1], "shards": {"chemistry": 8}},
  "adjoint": {
    "functional": {"mean": "O3", "where": {"lev": 1}, "over": "time"},
    "wrt": ["params:numeric", "u0", "fields:NEI2016.*", "forcing:*"],
    "checkpoint": {"every": "macro_step", "store": ["memory", "disk"]}
  }
}
```

**eqice, PISM's `IceModel::step` (M4b):**

```json
{"schedule": {"sequence": [
   {"solve": "ssa", "unknowns": ["ssa.u", "ssa.v"],
    "method": {"picard": {"freeze": ["ssa.nuH"]},
               "linsolve": {"gmres": {"precond": "bjacobi_ilu0", "fallback": "asm_lu"}},
               "converged": {"rel_change": "ssa.nuH", "tol": 1e-4}, "maxiter": 300,
               "recover": [{"underrelax": 0.8}, {"scale_param": "ssa.epsilon", "by": 4, "max": 3}]},
    "warm_start": "previous"},
   {"map": "yield_stress"},
   {"leaf": ["age", "energy"], "alg": "IMEXEuler", "imex": {"implicit": "column", "explicit": "stencil"},
    "dt": "accumulated"},
   {"leaf": "flow", "alg": "ForwardEuler", "dt": "step"},
   {"map": "enforce_consistency"},
   {"map": "front_retreat"},
   {"leaf": "source", "alg": "ForwardEuler", "dt": "step"},
   {"map": "iceberg_removal"},
   {"subcycle": {"leaf": "hydrology", "alg": "ForwardEuler", "dt": "step"}, "limits": ["hydrology.cfl", "hydrology.diffusive"]},
   {"every": {"map": "bed_deformation"}, "period": "3650 day"}
 ]},
 "step": {"limits": ["sb.cfl_2d", "energy.cfl_3d", "geometry.diffusivity", {"max": "21900 day"}],
          "hit": ["output", "forcing_refresh"], "resolution": "1 s"}}
```

**EqWeFiC, the WRF step (M7, sketch):**

```json
{"schedule": {"sequence": [
   {"split_explicit": {"slow": "dynamics", "fast": "acoustic", "alg": "WRF_RK3", "substeps": 6,
                       "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}},
                       "frozen": [{"every": "radiation", "period": "10 min", "hold": "tendency"},
                                  "surface", "pbl", "cumulus"]}},
   {"leaf": "microphysics", "alg": "ForwardEuler", "dt": "step", "bind_dt": {"wsm6.dtcld": "leaf"}},
   {"every": {"leaf": "chemistry", "alg": "Rodas3", "linsolve": "sparse_block_lu"}, "period": "chemdt"}
 ]},
 "step": {"dt": 40.5},
 "precision": {"default": {"state": "f32"}, "chemistry": {"state": "f64"}}}
```

## 5. Methods

Every family is generic over its tableau. Each provides:
- a step;
- an embedded error estimate, where the method has one (Euler, SSPRK33, SSPRK104, WRF_RK3, IMEXEuler and the θ-method do not, so their leaves give `dt`, D52);
- optional dense output;
- a declared requirement set (needs J? W? HVP for its adjoint?);
- a **discrete adjoint step** (D4).

| Family | Methods (v1 first, others later) | Adjoint needs |
|---|---|---|
| Explicit RK | Euler, Heun, **SSPRK33, SSPRK43**, RK4, **Tsit5**, BS3, SSPRK104, **WRF_RK3** | `vjp_u`, `vjp_p` at stored or recomputed stages |
| Rosenbrock / ROW | **Rosenbrock23**, ROS2, ROS3P, **Rodas3, Rodas4**, Rodas5P; KPP's Ros2/3/4 and Rodas3/4 for WRF-Chem parity | plus `Wᵀ` solves (reused LU) and `hvp_u` for ∂J/∂u |
| SDIRK / ESDIRK | **BackwardEuler**, TRBDF2, SDIRK2, Kvaerno3/4 | `Wᵀ` solves at converged stages (IFT) |
| BDF | *post-v1* (D35): variable order 1–5, fixed-leading-coefficient form | tape-fixed coefficients → linear recursion backward |
| ARK IMEX | **IMEXEuler** (PISM's "explicit horizontal at old time"); ARS222, KenCarp3/4 post-v1 (D35) | ERK and SDIRK parts combined |
| Legacy fixed | θ-method (WRF chem mixing), single-step FE/BE | as above |
| Split-explicit | WRF RK3 + forward–backward acoustic (M7) | composition of the above |

**Why these are written rather than wrapped, and what is borrowed** (D31): the discrete adjoint of each family must read the forward step's stage internals, and lane pools need one vectorized step with a controller per lane; neither OrdinaryDiffEq nor diffsol offers that. Coefficients are not re-derived: tableaus come verbatim from `OrdinaryDiffEqRosenbrockTableaus`, `OrdinaryDiffEqSSPRK` and `OrdinaryDiffEqSDIRK`, cited in the spec. OrdinaryDiffEq (Julia) and diffsol (Rust) are the tier-2 oracles for order and trajectory; `SciMLSensitivity.ReverseDiffAdjoint` through OrdinaryDiffEq's own `Rosenbrock23`, `SSPRK43` and `TRBDF2(autodiff=false)` is the oracle for each hand-written family adjoint on toy problems, alongside Enzyme-on-step.

### 5.1 Controllers

- PI with OrdinaryDiffEq's defaults per method, I, and PID (Söderlind). The constants are `OrdinaryDiffEqCore`'s (`PIController`, `PIDController`), copied with citation; reseact's `pictrl_ros23`/`pictrl_ssprk43` already did this.
- Fixed dt.
- A non-finite error estimate counts as a reject.
- A `dt_min` guard returns a retcode instead of hanging (the Rust driver lacks this today).
- `maxiters` is per leaf.

### 5.2 Error norms

- Hairer RMS over the leaf's DOFs, always accumulated in f64 (D13), in a fixed order (D10).
- `dt_scope` is one of `global`, `shard` or `cell`. With `shard` or `cell` the norm is per shard or per cell.
- `cell` runs on lane pools (§7.6). Its results do not depend on how cells are sharded.

### 5.3 Domain enforcement

`domain: {nonnegative: …, on_violation: reject | clip}`. The default is reject, checked on accepted states and optionally on Rosenbrock stage values (the pre-dawn NO failure). `clip` is still supported; its adjoint is a mask.

## 6. Linear and nonlinear solvers

### 6.1 W matrices

W is kept structured and never assembled dense:

| `linsolve` | Structure | Implementation |
|---|---|---|
| `block_lu` | per-cell n×n | Lane-SoA batched LU. Each LU operation is vectorized across all lanes of a shard. Pivoting is optional (reseact uses none). Starts from reseact's `blocksolve` algorithm (`rx_traced_integrator.jl:110-135`: SoA, dense, no pivot, untyped), typed over U10's `LaneBlocks` layout; EarthSciMLBase's `BlockDiagonal` LU (`blockdiagonal.jl:180-217`: AoS `(n,n,ncells)`, generic `T`, optional pivoting, GPU-tested) is the oracle. On a leaf whose states have mixed shapes over shared cell axes (`cell_block` storage, D179) it factors each cell block with `dense_lu`'s arithmetic, block after block. |
| `sparse_block_lu` | sparse per-cell blocks | Both runtimes assemble the Jacobian bands and diagonal into sparse columns, using the same cell partition as `block_lu`. LU uses partial pivoting within each cell, on rows equilibrated by powers of two as every LU's are (spec/methods.md §4.2, D194), and stores the resulting fill. Forward and transposed solves use the same factors. |
| `static_block_lu` | sparse per-cell blocks, fixed pattern | Each cell's block is eliminated without pivoting in the order the plan records for its operators' `structure.block`, over the pattern of their Jacobians' entries and its fill, worked out once when the leaf is built (spec/methods.md §4.2, D246). The factorization and the solves are one fixed sequence of operations across all lanes, with no data-dependent branch or shape, so a device backend can batch it; the rows are not equilibrated. KPP's `KppDecomp` is the same kind of solver. |
| `banded` / `block_tridiagonal` | per column | Batched Thomas / block-Thomas across the columns of a shard. |
| `krylov` | global sparse | GMRES(m) and BiCGStab, distributed (D12). Julia: Krylov.jl (`gmres`, `fgmres`, `bicgstab`, with `M=`/`N=` `ldiv` preconditioners). Rust: faer's `bicgstab` with its `Precond` traits, plus an in-house GMRES(m). Preconditioners, in-house in both: block-Jacobi ILU(0); ASM (overlap 1, LU subdomains); column-block-Jacobi for 3-D implicit operators. |
| `matrix_free` | any | `J·v` from band models, with DifferentiationInterface pushforwards (Julia) or FD (Rust) as a fallback. |

**Transposed solves for the adjoint** reuse the forward factorizations for Rosenbrock, whose W is formed at the step's start: LUᵀ, and Krylov on `Jᵀ` with the transposed preconditioner. SDIRK needs W at each converged stage instead (D42): per-cell and per-column solvers refactor there, and Krylov leaves use the forward factorization as a preconditioner for the exact transposed system.

### 6.2 Nonlinear solvers

- Newton with the structured J; inexact Newton–Krylov (Eisenstat–Walker); Picard (§3.4).
- Pseudo-transient continuation (PTC), which replaces eqice's hand-written pseudo-time relaxation.
- Backtracking line search; Anderson acceleration.
- Convergence criteria on the residual or on the relative change of a named observed (PISM's ‖ΔνH‖/‖νH‖).
- **Julia:** NonlinearSolve.jl supplies all of the above (`NewtonRaphson`, `PseudoTransient`, `TrustRegion`, Broyden/Klement; LineSearch.jl; Anderson via its FixedPointAcceleration extension), with the structured W and Krylov.jl reached through a `LinearSolveFunction` (D32). The named-observed criterion is a custom termination condition. **Rust:** in-house.

### 6.3 `solve` nodes (nested algebraic, D3a)

- Warm start from the previous solution.
- `recover` ladder: under-relaxation, scaling a regularization parameter, reverting to the warm start.
- The converged z is stored on the tape for the adjoint.
- **Bounds (D95):** an unknown whose model variable carries `lb` or `ub` (numbers, or references to variables that do not depend on it; U18) makes the solve a mixed complementarity problem: projected PTC, semismooth Newton on `z − mid(l, z + g, u)`, or projected Picard, converging on that reformulated residual. The residual's sign is fixed (rhs − lhs, the pseudo-time rate of its unknown) and the planner checks it on the diagonal. The adjoint differentiates on the active set the tape records (spec/adjoint.md §4.6, spec/tape.md §2). First user: MOSAIC's MESA solid–liquid equilibrium in EqWeFiC (solid salts ≥ 0).
- **Adjoint (IFT):** one transposed solve, `g_zᵀ μ = λ_z`, per step. Integrator code in both languages; in Julia `SciMLSensitivity.SteadyStateAdjoint` is an acceptable implementation of the same thing (D32).

### 6.4 Index-1 DAE (D3b; implemented at M4b, D122)

- Semi-explicit form: `u' = f(u,z)`, `0 = g(u,z)`. `M = diag(I,0)` is implicit and never assembled.
- Methods: stiffly accurate Rodas (Rodas3, Rodas4, Rodas5P), stiffly accurate ESDIRK (TRBDF2, Kvaerno3, Kvaerno4); BDF post-v1 (spec/methods.md §14).
- The residuals pair with the unknowns by structural matching (D120).
- Consistent initialization solves `g(u, z) = 0` for z with u held, at the start of every invocation of the node (D122).
- The Newton system is block 2×2. It is solved by Krylov with a field-split preconditioner: the column or block preconditioner for u, and the SSA preconditioner for z.

## 7. Partitioning and execution (D6, D10, D11)

Specified for shared memory (M3) in [`../spec/partitioning.md`](/spec/partitioning/).

### 7.1 Decomposition

Horizontal only, so columns stay whole:
- Ranks form a 2-D block grid.
- Tiles subdivide a rank for threads.
- Staggered faces: cell i owns face i, its low (west/south) face. The tile that owns the last cell N on an axis also owns face N+1. This matches EarthSciDiscretizations ("face i is the lower (western) edge of cell i").
- Halo width is the maximum stencil radius per axis over the operators that rank runs.

### 7.2 Per leaf

| Leaf locality | Execution |
|---|---|
| stencil | Exchange halos of the variables the operator reads (width = its radius) **before each stage**, then run the range-restricted RHS per tile (U3). In shared memory the exchange is a barrier. |
| column | Shards of whole columns gathered into lanes. No communication. |
| pointwise | reseact-style shards: lanes gathered from any of the rank's cells, across levels and columns (§7.7), integrated with per-cell (lane pool) or per-shard dt, then scattered back. No communication until the leaf ends. Re-sharded as stiffness changes (§7.6). |
| global | Distributed Krylov / Newton and deterministic reductions. |

### 7.3 Executor contract

Taken from reseact's `shard_exec.jl`:
- Executors are stateless.
- Inputs: lane state, forcing slice, parameters.
- Outputs: new state, partial error sums, per-shard `dJ/dp`.
- Reductions run in shard order, then rank order.

v1 executors are threads (dynamic assignment of fixed-content shards to threads, which keeps D10 intact) and MPI ranks (Julia MPI.jl, Rust rsmpi).

Threads need a reentrant RHS in **both** languages (U4). Julia's `f!` is not reentrant: it uses a process-global forcing epoch, captures forcing buffers by alias, and threads internally when Polyester is loaded. EarthSciAST 0.5.0 adds the reentrant entry in both languages: `rhs_program(problem)` returns an `RhsProgram`, with per-caller workspaces and immutable forcing sets.

### 7.4 Deterministic reductions (D10)

- Partial sums are gathered in rank order, reduced at the root, then broadcast. `MPI_Allreduce` gives no ordering guarantee.
- Max norms and minimum dt are exact under any order.

### 7.5 Forcing

- **Rank windows.** Each rank reads its own block plus halo, using U11's name-keyed `select`.
  - Files chunked by whole global levels (GEOS-FP 0.25° is chunked `[1,1,721,1152]`) gain nothing from windows. N ranks on a node decoding the same file inflate decompression N times.
  - For those files, use one decoder per node with an MPI scatter, or convert to Zarr at fetch time.
- **Refresh stops.** A macro step stops at every provider refresh time in `(t0, tf]`. That interval is half-open on the right, so a boundary landing on `tf` fires (reseact's fencepost bug).
- **Buffer selection by stage time uses `[t_k, t_{k+1})`.** A stage evaluated at exactly `t_{k+1}` must see epoch k+1.
  - The models' `frac`-based blend weight is 0 at record times. With the old bracket still loaded, such a stage would read record k instead of k+1. (Found by reading; reseact refreshes after the step, `adjoint_gradient.jl:1046-1056`.)
  - So steps never cross an epoch boundary, and the next epoch is resident (prefetched) when a final stage lands on it.
  - A blend weight that is continuous at record times, a model-side fix, would also remove the hazard.
- **Prefetch** decodes upcoming epochs on background workers, forward or in reverse for the adjoint (U11).
  - The "98% of 0.25° forward wall time" figure predates EarthSciIO's variable, window and record pushdown. With variable pushdown alone the projection is about 180 s per refresh, which still needs re-measuring.
  - Prefetch hides refresh only up to the compute time per epoch, so decode cost has to come down first.

### 7.6 Dynamic partitioning as stiffness changes

*The normative rules are in [`../spec/partitioning.md`](/spec/partitioning/) (D97–D104); this section keeps the design reasoning.*

Yes. Partitions can change during a run. What may change, and on what signal, depends on whether the change can alter results:

| What changes | Alters results? | Allowed signal | When |
|---|---|---|---|
| Shard **assignment**: which executor runs which shard | No | anything, including wall-clock time and work stealing | any time |
| Shard **composition**: which cells share one controller | Yes, under `dt_scope: shard` | deterministic signals only: each cell's accepted + rejected steps and Newton iterations in the previous macro step, the Gershgorin stiffness estimate, solar zenith angle, level | macro-step boundaries |
| Rank and tile **geometry** | Yes (halo and reduction order) | a deterministic cost model, e.g. ice-free cells in PISM or the active fire band | checkpoint boundaries, by redistribution as on restart (after v1) |

**Lane pools make per-cell dt cheap.**
- Each SIMD lane integrates one cell with its own controller.
- When a lane finishes its interval, it is refilled from a work queue and the batch compacts.
- A cell's step sequence then no longer depends on which cells share its batch. Composition stops mattering, and chemistry becomes bitwise invariant to shard, thread and rank count.
- That holds only if every lane runs the same instruction sequence: pad remainder lanes instead of running a scalar tail, and fix FMA contraction.
- Load balancing can then use any signal, wall-clock included.

reseact's per-cell and per-bucket attempts lost to a roughly 3 ms per-call floor in XLA:CPU. Native CPU (D11) has no such floor, so the measured 6× gap is the expected win.

**Groups of a subcycle under `tolerance`, evaluated together.** The groups of a grouped subcycle (levels of a column, say) take steps of their own, but until their steps differ in number they evaluate the same documents in the same order. Julia evaluates those together, with a value per lane where the groups differ in the time or the step length ([`../spec/partitioning.md`](/spec/partitioning/) §3.5). Rust does the same for subcycles under `limits` and runs the groups of one under `tolerance` alone.
- *The same in both languages:* the cycle of positions in the child that decides which evaluations meet; each group's control, a function of scalars only; and a batch fixed for the whole subcycle, in which a group with nothing to evaluate at a position is masked. A pass over only the lanes present is a processor's choice with the same results.
- *Different:* Rust holds each lane's place in the child as data and steps all lanes through it. A Julia child is a tree of nodes that call each other, and a group's place in it is its call stack. So each lane keeps its stack in a task of its own, and an evaluation is where it waits. The driver resumes one lane at a time, in lane order, on its own thread. Tasks here carry no parallelism, and the thread count cannot change an order. The gain is that a group's arithmetic is the code that runs it alone.
- *For a compiled step on a GPU:* the cycle of positions, the control over scalars, the fixed batch and its masks are what such a step is built from, as arrays with a lane axis and fixed shapes. The tasks are not reused: there the child is one traced program, and no lane waits.

**Cross-rank migration of pointwise work.** A lane is self-contained: its state, gathered forcing, geometry and parameters. An overloaded rank can ship lanes to an idle one and receive the results back. This addresses day/night imbalance between ranks. Planned after M5 (M5b).

**Adjoint impact (§10).**
- Under D10, replaying a macro step from its checkpoint with the controller *on* reproduces the forward step sequence bitwise. So the tape stores per-cell step counts, or a hash, to verify the replay, not per-cell dt sequences.
- Checkpoints carry each cell's dt and controller history.
- With `dt_scope: shard` and dynamic composition, the composition used in each macro step is recorded when it changes.

### 7.7 Splitting chemistry columns vertically

Yes, and the design already allows it.
- Chemistry is pointwise, so its shards are arbitrary sets of cells, not columns. "Columns stay whole" (§7.1) applies only to the geographic rank and tile decomposition, so that column operators (PBL, enthalpy, radiation) stay local.
- Within a rank, chemistry lanes can mix any levels and columns. Gathering by level band costs the same as gathering by column: one index-list gather from the species-major arrays.
- **Recommended bucketing key:** the cell's cost in the previous macro step. Level band and solar zenith angle predict cost at cold start and at the terminator.
- With per-cell dt (lane pools), grouping only affects SIMD efficiency: lanes with similar step counts finish together. With per-shard dt, grouping by stiffness directly cuts wasted steps.

**Exception.** If a run config couples chemistry with vertical mixing in one leaf (`coupled` over chemistry and PBL diffusion, as some CTMs do), that leaf's locality is `column`. It cannot be split vertically without changing the numerics.

### 7.8 GPU via XLA (Julia, v1; D15)

*The normative text for device steppers is [`../spec/device.md`](/spec/device/) (D296); this section keeps the design reasoning.*

**Shape of the GPU path.**
- Each leaf step (RHS, stages, linear solves, error norm, controller) is lowered to **one XLA program**, traced by Reactant from the same kernel-layer code the native CPU path runs.
- The RHS and band models come from EarthSciAST's direct StableHLO emitter (U13), so there is no buffer handoff between XLA and CUDA.
- The host is touched only at macro-step and epoch boundaries, for MPI, and for output.

**Rules on the XLA path:**
- **Static shapes.** Lane pools have a fixed capacity and refill in masked chunks. Shard composition is a runtime gather-index input, so re-sharding never recompiles. Programs are per tile, which bounds compile time.
- **Speed first, deterministic run to run.** On XLA the aim is the fastest program, not bit-for-bit agreement with the native path or with another decomposition. XLA results agree with native to tolerance. What stays required is bitwise run to run on one device (the M5g gate) and, per D10, for a fixed decomposition. XLA's deterministic-ops mode is on.
- **Sums.** Folds in emitted code are fixed balanced trees in Float64 and, where precision is unspecified, in Float32 (EarthSciAST#807). On a 500-column, 72-level column sum, the tree took 666 µs per call against 873 µs for `stablehlo.reduce` in Float64, and 136 against 142 µs in Float32. A balanced tree is both the fastest form measured and fixed.
- **Parallelism.** XLA can generate multi-GPU halos. Its SPMD partitioner (Shardy/GSPMD) emits `collective-permute` halo exchanges for slices, pads and windowed ops on a dimension sharded across devices. Today's emitter output just doesn't take that path, for two reasons:
  - **Layout.** The state is one flat rank-1 vector, so the only axis to shard is the flat one. For column-major `[lon, lat, lev]` blocks a contiguous slab is a band of levels: a vertical decomposition (D20 rules it out).
  - **Reads.** Stencil reads are constant-index gathers. The partitioner cannot see that they touch only neighbours, so it all-gathers the whole field instead of exchanging a halo. reseact chose gathers deliberately: slice-form reads made compile time blow up, and gathers cut `@compile` from 894 s to 207 s.

  There are two ways to get XLA halos (U13 §6):
  - **A. Manual SPMD (preferred).** Each device runs its tile fragment (U3/U13), and the integrator emits `collective_permute` between stages inside an `sdy.manual_computation` region. Reactant 0.2.291 has raw MLIR builders for both ops but no high-level wrapper, so this needs a spike.
    - A spike on 2026-11-26 (Reactant 0.2.309, four virtual CPU devices, a 1-D periodic diffusion stencil with SSP-RK2) built the region and the halo `collective_permute`s with the raw builders, inside one traced `while` loop, plus one `all_reduce` for the norm. It works. The state agreed bitwise with the single-device program and across reruns. Per step: 79 µs against 16 µs on one device at 4,096 cells, where the four exchanges per step dominate; 155 against 221 µs at 65,536 cells; 552 against 8,544 µs at about a million cells. One program per device per stage with halos through the host (the fallback) cost 273, 915 and 5,674 µs. Compile took about 3 s in every form.
    - The same spike ran EarthSciAST's own tile fragment in the region: the interior tile program of a periodic 1-D PPM advection fixture, called at both stages of each SSP-RK2 step on four devices (8 owned cells, a halo of 3). The halo rows were swapped with `collective_permute` between stages. After 20 steps the state was bitwise identical to the whole-domain fragment on one device, and the operator appeared once in the module.
    - Open: one manual region runs the same code on every device, but boundary and interior tiles are different tile-class programs (up to 3^D). A likely answer is all class programs in the one program, with each device selecting its branch by `stablehlo.case` on `stablehlo.partition_id`.
    - The global norm's `all_reduce` sums the per-device partial sums in XLA's order, so it differed from the single-device norm by about 1e-16. Agreement across decompositions is not required. A per-step norm cost the same either way at 4,096 cells: 105 µs per step with `all_reduce`, 105 µs with an `all_gather` of the partials and a fixed-order sum, against 79 µs with no norm. At 65,536 and about a million cells the gather form was no slower: 280 against 298 µs, and 2,341 against 3,052 µs. Those two sizes ran beside another job, so only the ordering is reliable. The gather form is fixed by construction, so global norms and dot products use it.
    - **Decision (boundary tiles):** one program per leaf step holds every tile-class program, and each device selects its branch with `stablehlo.case` on `stablehlo.partition_id`.
  - **B. Automatic.** Emit one N-D tensor per variable, sharded on lon/lat, with stencil reads as static slices, and let the partitioner insert the halos. This reopens the slice compile-time problem, and it rewrites the emitter's value model.

  The fallback if A fails is one program per device per stage, which breaks "one program per leaf step" for stencil leaves only. Norms and Krylov dot products use an all-gather of per-device partial sums and a fixed-order sum. Across nodes, MPI exchanges halos on the host.
- **Adjoint.** The method-level adjoint kernels lower the same way. Checkpoints live in device memory and spill to host. The Enzyme-on-step oracle stays on CPU.

**Precision.** The hardware target is unknown, so precision is a run-config choice:
- On FP64-strong GPUs (A100/H100), the state stays f64.
- On FP64-weak GPUs, use f32 state for dynamics and transport (allowed only where the document leaves precision unspecified, D29/U14) and f16/bf16 W (§8).
- The direct emitter accepts only Float64 today, so f32 emission (U5, U13) is needed by M5g.
- Executors are per leaf, so chemistry shards can stay on CPU cores while transport runs on the GPU.

### 7.9 Columns beside a transport: a recorded lift with a host

A component mounted with `lift_over` can be planned as one cell, with its equations written once whatever the grid (`lifts: "recorded"`, spec/plan.md §7.8). The components that are not lifted, the **host**, then have a plan of their own over the whole field, and the run alternates between pieces of the host and pieces of the cells.

What the two sides read of each other falls into three cases, which the planner tells apart from the equations alone:

| The value | When it is evaluated |
|---|---|
| A value of the cells that changes with the cells only | Once, when a piece of the host begins |
| An input of the cells, from the host | Once, when a piece of the cells begins |
| A value of the cells that follows the host's state (a column's diffusivity read by the transport) | With every evaluation that reads it, at that evaluation's state |

The third case runs in **steps** that the plan lists for each document of the host: the host's document evaluates the inputs of the columns over the field, each column's document evaluates its values, and the host's document reads them as array parameters. A second step exists only where the host makes an input of a first step's value.

- The work is fixed when the plan is made. A run compares no states, so the same form serves a batch of fixed shape on a GPU. The planner names the steps that several evaluations share (`following.invariant`): those that read nothing the node changes, once for a run of the node, and those that an operator held once for several states reads, once for all of them. It is the rule of a solve's invariant observeds (spec/plan.md §6.13), with the same bits. A held input (§5.4.1) is another thing: it may differ from the value at the evaluation. Where a column scheme read at every stage costs too much, the model or the run config holds it (`hold`, `frozen`, `step_start`, a map into a state), which is visible in the schedule.
- The columns' documents are evaluated for several columns in one call, as many as the run takes together, by the lane programs that the columns' own maps use, here with a whole column as a lane. A lane holds the column's state and those of its parameters that may differ between columns, which the runtime knows by name before the run (spec/plan.md §7.8): a scalar as a value of the lane, an array as a buffer with the columns side by side, into which the values of the field are written once and which the program reads in place. So the arithmetic on what a column is given is shared by the call too, and not done for one column at a time before it. A document with a rule that a lane does not hold is evaluated one column after another.
- The array inputs of a document are formed in one place in the runtime, and the steps run there. Every kind of read (a stage, a frozen operator, a held input, a map) thus goes the same way.
- The derivative of such a value with respect to the host's state crosses the lift twice and is in neither plan, so a node that needs it is refused.

## 8. Mixed precision, including float16

Partly. Low precision is safe where its errors are self-correcting (linear algebra inside iterations, preconditioners, stored tables). It is not safe for the state. Adopted as D18, which amends D13 with precision **roles** per leaf, and qualified by D29:

- A **declared** `element_type` (document or variable) is semantic and binding. The state and RHS evaluation follow it exactly (esm-spec §11.3.1). EqWeFiC's real*4 ports declare Float32.
- Where precision is **unspecified**, the run config chooses the state and RHS roles, and the error is judged against the tolerances (U14).
- Mixed precision across leaves (f32 transport, f64 chemistry) is legal there, because conversions happen at leaf boundaries in the integrator, not inside an expression, so `mixed_element_type` never arises.
- Linear-algebra and storage roles are numerical choices in every case.
- **EqWeFiC (D30).** The WRF meteorology documents leave `element_type` unspecified, so f64 chemistry can read them legally. The run config may still choose f32 for dynamics. Bit-faithful real*4 rounding is given up. EqWeFiC's tests already run in f64 against real32 WRF at rel 1e-5, and its 3-D agreement target is statistical. No widening operator is needed.

| Role | Allowed | Default |
|---|---|---|
| time, dt, error norms, reductions, adjoint accumulators | f64 only | f64 |
| state `u` and stage vectors | f32, f64; must equal a declared `element_type` | declared `element_type`, else f64 |
| RHS evaluation | f32, f64 (≥ state); must equal a declared `element_type` | state |
| Jacobian / W storage | f16, bf16, f32, f64 | RHS |
| LU factors, preconditioners | f16, bf16, f32, f64 | RHS |
| forcing and lookup-table storage | f16, bf16, f32, f64 (upcast on load) | source |

**Why the state cannot be 16-bit.**
- **f16:** ranges from 6e-8 (subnormal) to 65504 with about 3.3 significant digits. reseact's species span 1e-26 to 1e-13 (NO reaches 1e-26 at night).
- **bf16:** has f32's range but only about 2.4 digits, so small increments vanish (u + du rounds back to u).
- **Flux-form mass conservation** needs consistent sums.

**Where 16-bit helps:**
1. **W factorizations inside Newton (SDIRK, BDF) or Rosenbrock-W methods** (Rosenbrock23, ROS34PW). An inexact W only slows Newton or keeps the W-method's order. Classical Rosenbrock methods (Rodas) assume an exact J, so the planner refuses a low-precision W with them unless overridden. Low-precision *factors* also perturb the identity in W, not only J. Newton corrects that and Rosenbrock23's second stage mostly does, but a linearized one-stage step has nothing after it that would, so its increments keep an error at the factors' precision unless it refines (spec/methods.md §4.5).
2. **Mixed-precision iterative refinement:** factor in f16/f32, compute residuals at state precision, refine 1–3 times. This recovers full accuracy when W is well conditioned, and `I − γhJ` is near identity at chemistry step sizes. The run config fixes the number of sweeps, and no residual test ends them, so every lane does the same operations and the adjoint's solve is the transpose of the forward one (spec/methods.md §4.5).
3. **Krylov preconditioners** (ILU, block Jacobi): their accuracy affects only iteration counts.
4. **Memory:** CBM-Z block Jacobians on d05 drop from about 220 GB at f64 to about 55 GB at f16 *(est.)*.

**Requirements.**
- f16 needs diagonal equilibration (scale W by the error weights `atol + rtol·|u|`) before casting, to avoid overflow and underflow. bf16 can skip it.
- On v1's CPUs, native 16-bit arithmetic exists only on recent hardware (AVX512-FP16, AMX-BF16, ARM SVE). Elsewhere it is storage-only, converted to f32 for arithmetic, so the gain is memory and bandwidth. Large speedups wait for GPUs.
- **Julia:** `Float16` is native; `BFloat16s.jl` adds bf16.
- **Rust:** the `half` crate provides both on stable; the primitive `f16` is not yet stable, as far as I know.

**Adjoint and determinism.**
- The adjoint transposes the low-precision factors and runs the same refinement. Gradients stay consistent with the computed trajectory to the error the refinement leaves, not to 1e-11.
- Precision conversions are deterministic, so D10 is unaffected.

## 9. Events, maps and callbacks (v1)

- **Discrete events:** preset times, periodic, and condition-at-step-end. These cover forcing refresh, output, checkpoints, `every`, and `.esm` `discrete_events`. In Julia they *are* DiffEqCallbacks' `PresetTimeCallback`, `PeriodicCallback` and `DiscreteCallback`, so EarthSciAST's existing composed data-refresh, output-sink and checkpoint callbacks plug in unchanged (D33).
- **Maps** inside the schedule.
- **Callbacks are propagated into every leaf and substep.** This is the bug that broke OrdinaryDiffEqOperatorSplitting; the fix is propagation, not a new callback vocabulary.
- **Continuous root-finding events are not in v1.** No v1 model needs them; the fire ignition time is a per-cell interpolation map.
- **Firing decisions are recorded on the tape** and held fixed in the adjoint.

## 10. Adjoint (D4, D5)

**Functional.**
- `J = Σ_k φ(u(t_k)) + ∫ ψ(u,t) dt`.
- φ and ψ are named observeds or reductions given in the run config.

**Forward pass.**
- Record the tape:
  - accepted `(t, dt)` per leaf per shard (for `dt_scope: cell`, only per-cell step counts or a hash);
  - shard compositions, when they change;
  - converged `z` from `solve` nodes;
  - map masks, event firings and epochs.
- Checkpoint at macro-step boundaries: state plus each cell's dt and controller history. Storage is an in-memory ring plus disk, with an optional revolve schedule for 0.25°-class runs. The schedule is computed by the planner with Checkpointing.jl and written into `plan.json`; both runtimes execute it and neither implements revolve (D34). At 0.25° (about 188 GB for 5 days) each rank keeps its own store on node-local scratch.

**Backward pass, per macro step in reverse:**
1. Restore the checkpoint.
2. Replay forward, storing stage states per shard. Because of D10, the controller can stay on: it reproduces the forward sequence bitwise, which the recorded counts or hash verify. Where the tape holds a `(t, dt)` sequence, the controller can be turned off instead. Each runtime can cache up to 2 GiB of additional data per macro step for the adjoint. Both count the Rosenbrock factors of `W` and the Jacobian values at the start of each Rosenbrock step. Julia also counts stage data. Rust always stores stages (`y` and `k`) in `StepRecord` outside this budget. The adjoint recomputes any data that did not fit, yielding a bitwise identical gradient. The limit is a constant of each runtime and not a plan or run-config key, because it changes no result.
3. Run the family adjoint steps in reverse schedule order.

Under D10 the replay is **bitwise** equal to the forward pass, so the replay-versus-next-checkpoint check becomes an equality test (reseact had to use 1e-6).

**Primitives.**

| Primitive | Source |
|---|---|
| `vjp_u`, `vjp_p` (including array parameters), `vjp_forcing` | EarthSciASTDiff band models in both languages (U7). `vjp_u` of an operator whose Jacobian no reverse step forms (explicit leaves, the explicit part of IMEX) is a product document of its own, not the transposed bands (spec/plan.md §6.6). Recurrence and scan operators get dedicated VJP models (U9). |
| Rosenbrock second order: `∇_u`, `∇_p`, `∇_F` of `μᵀJ(u)w`, and `∂f_t/∂u` where a method uses `f_t` (nonzero inside forcing brackets) | Second-order band models, one contraction per step (U8) |
| `Wᵀ` solves | Reused factorizations for Rosenbrock; the exact system at each converged stage for SDIRK (§6.1, D42) |

Julia additionally has AD on the RHS as a fallback for primitives, through DifferentiationInterface (`AutoEnzyme` pullbacks, `AutoForwardDiff` pushforwards; D38), and two step-level oracles: Enzyme on a whole step, and `SciMLSensitivity.ReverseDiffAdjoint` through OrdinaryDiffEq's implementation of the same method (D31).

**Forward sensitivities (D36, Julia, v1).** `Dual` numbers are pushed through the whole integrator: state, stages, error norm and controller. Because the controller sees the tangents, the sensitivity includes the dt tangents reseact's prototype carried (survey §2). This is the `ForwardDiffSensitivity(convert_tspan=true)` pattern applied to our integrator and costs no integrator code beyond keeping it generic over the scalar type (D13). It is also the tangent side of the dot-product gate below.

**Accumulation.**
- Parameters: per-shard partials, reduced in fixed order.
- u0: `λ(t0)`.
- **Gridded fields:** `vjp_p` into array parameters. EarthSciASTDiff 0.1.0 mapped parameter columns only through the scalar `p`, so array-parameter gradients were silently zero; U7, released in EarthSciASTDiff 0.2.0, makes array parameters real columns.
- **Forcing:** accumulated per **provider record**, not per integrator epoch, since GEOS-FP's collections are not co-phased. A slot→record map comes from the tape. The model's own time-blend expression is in the forcing band model, so the chain rule into both bracketing records is automatic.
- **Writing forcing gradients:**
  - A record's gradient is complete only after both brackets containing it are processed, so records finish in descending time order. Gradient sinks therefore use indexed (positional) writes (U12), with one store per forcing cadence.
  - Halo contributions are summed into the owning rank, in a fixed order, before writing.
- Field and forcing gradients stream to EarthSciIO sinks (U12).

**Validation gates.** See the M4 acceptance criteria in §14 and [D272](/decisions/#decisions).

- Julia's dot-product identity per leaf step, per macro step and over the whole run.
- Hand adjoint against the Enzyme-on-step oracle (Julia).
- Bitwise replay.
- Julia ↔ Rust gradient agreement at tolerance.

Frozen-tape finite differences (`fd_gradient`) are a conformance check on small fixtures (spec/adjoint.md §7.2).

## 11. Output and restart

- **Output:**
  - EarthSciIO streaming sinks with per-rank `region=` writes (U12).
  - `saveat` uses step-hitting or method dense output.
  - Accumulators, such as precipitation totals, are auxiliary integrated states added by the planner.
- **Restart:**
  - State, controller state (dt, PI history), `solve` warm starts (SSA velocity), forcing epoch and tape position.
  - Restart is bitwise for the same decomposition (D10). It comes from the integrator's own restart store; EarthSciAST's checkpoint sink promises only tolerance-consistent continuation because it holds no integrator internals.
  - D198: `restart.every` writes a restart file (a checkpoint, the step counts and the output streams' record counts; spec/tape.md §6) at each restart time, which is a tstop; `restart.from: "latest"` resumes from the newest one and reopens the Zarr streams there, so one job script, resubmitted under a wall-clock limit, finishes a long run bit for bit. Rust runtime only so far; the Julia planner writes the plan's `restart` and the Julia runtime refuses it.
  - Rust's writer handles f64 only today; f32 state (M7) needs U12's types.

## 12. Spec, conformance and repository layout

```
spec/                       integrator spec (markdown), run-config + plan JSON Schemas
julia/EarthSciIntegrator.jl/
rust/                       crates: earthsci-integrator (core), -planner, -solvers, -mpi
tests/conformance/          small .esm + run configs; goldens (plans, trajectories, gradients); harness
docs/                       survey, decisions, architecture
```

**Conformance tiers:**
1. **Planner goldens:** byte-identical `plan.json` and derived documents.
2. **Methods:** convergence order on reference problems against OrdinaryDiffEq (Julia) and diffsol (Rust); dot-product adjoint tests per family, plus agreement with `ReverseDiffAdjoint` through OrdinaryDiffEq's own method on the same toy problem (D31).
3. **Cross-language trajectories:** Julia ↔ Rust at tolerance; bitwise within each language for a given decomposition.
4. **Model gates:**
   - reseact against the prototype;
   - eqice test F against the C++ dumps;
   - the EqWeFiC 24 h single-column run (SCM).

**Where the tiers run.** Tiers 1–2 and the single-rank parts of 3–4 run in ordinary CI. Multi-rank conformance (M5 onward) runs as a cluster job on 1, 2 and 4 ranks per fixture; GPU conformance (M5g) is opt-in in the same way as EarthSciAST's Reactant tests (`ESM_TEST_REACTANT=1`). Both are part of the M5 and M5g deliverables, not afterthoughts.

## 13. Upstream asks

RFC drafts for every ask are in [`rfcs/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/docs/rfcs). Needed-by dates reflect what the drafts found.

| # | Repo | Ask | Needed by |
|---|---|---|---|
| U1 | EarthSciAST | `solver.external` in the spec and schema | M2 |
| U2 | EarthSciAST | Per-term provenance (`equation_contributions`) carried through flatten | M2 |
| U3 | EarthSciAST | Range-restricted, DOF-subset RHS over a tile or a lane list, with halo reads and global indices (Julia `f!`; Rust slab tape); released in v0.5.0 | M3 (tiles, lanes), M5 (MPI) |
| U4 | EarthSciAST | Reentrant, thread-safe RHS entry point: Rust `RhsProgram` (`Send + Sync`); Julia `f!` without global forcing state; released in v0.5.0 (`rhs_program` in both) | M3 |
| U5 | EarthSciAST | Honour declared Float32 in integration: Rust (stop refusing), Julia (honour `element_type`), and the Rust XLA emitter; merged (EarthSciAST#773), released in v0.15.0, Julia native Float32 still pending | M5g, M7 |
| U6 | EarthSciAST | Strip mode for events, parameter updates and algebraic equations, plus standalone kernels for residuals, conditions, affects, limits and maps. Done: EarthSciAST#700, released in 0.15.0. `solve` nodes, DAEs, maps and step limits do not use it (D121, D132); events and parameter `update` rules may | M4b (conditions) |
| U7 | EarthSciASTDiff | ∂f/∂(forcing buffer) bands, and array parameters as real columns; released in 0.2.0 (EarthSciASTDiff#28) | M4 |
| U8 | EarthSciASTDiff | Second-order bands for Rosenbrock adjoints (`∇_u`, `∇_p`, `∇_F` of `μᵀJw`; `∂f_t/∂u`); released in 0.2.0 (EarthSciASTDiff#29) | M4 (Rust; Julia can use the D38 fallback) |
| U9 | EarthSciASTDiff | Filtered `faq`, non-`+` semirings, recurrences; `column_block` structure; dedicated VJP models; released in 0.2.0 (EarthSciASTDiff#35, #42), recurrences in Rust and Python only | M4 (reseact's `Mz` filtered prefix scan), M4b (eqice column contractions)/M7 |
| U10 | EarthSciASTDiff | Production-rate Rust assembly, after a catch-up step: Rust and Python lagged EarthSciAST (`aggregate`→`faq`, removed `VariableType`), so Rust did not compile against it and Python returned empty bands (both by reading, 2026-10-14); merged on `main` (EarthSciASTDiff#5, #8, #10, #12), released in 0.1.0 (commit 743d140) | M3 |
| U11 | EarthSciIO | Async prefetch (forward/reverse) and per-rank name-keyed windows | M5 |
| U12 | EarthSciIO | Rust streaming writer, multi-rank region writes, indexed time mode, f32/int types | M4 (Rust gradient sinks), M5 |
| U13 | EarthSciAST (Julia) | Traceable per-operator StableHLO fragments (`operator_ir`, `emit_fragment`), f32 emission, fixed-order folds; merged (EarthSciAST#775), released in v0.15.0 | M5g |
| U14 | EarthSciAST | Numerical vs semantic precision: an omitted `element_type` is unspecified, so the run config may choose (D29); merged (EarthSciAST#774), released in v0.15.0 | M5g, M7 |
| U15 | EarthSciAST (Julia) | Execute recurrences in the native compiler and the StableHLO emitter | M7 |
| U16 | EarthSciAST | `solver.time_span`, the run interval a document asks for (D60); released in v0.4.0 | M2 |
| U17 | EarthSciASTDiff | Time-derivative bands (∂f/∂t) specified and golden-gated, for Rosenbrock's `f_t` on time-dependent operators; done on `main` (EarthSciASTDiff#13), released in 0.1.0 (commit 743d140) | M3 |
| U18 | EarthSciAST | Variable bounds `lb` and `ub` (a number or a reference to another variable) on any variable, in the spec, the schema and every binding, validated and carried through flatten; esm 2.1.0, EarthSciAST#706 (D95) | M4b |
| U19 | EarthSciAST | A time per lane in lane programs (`RhsProgram::lanes` in Rust, `lanes` in Julia): lanes integrating under `dt_scope: cell` are at different times (D98); released in v0.16.0 (EarthSciAST#781: Rust `LaneProgram::eval_times_into`, Julia `rhs!` with a vector of times) and used by both runtimes' lane pools | M3 (performance only; correct without it) |

**Prerequisites the drafts uncovered:**
- **esm 1.3.0.** U01 and U14 ship in esm 1.3.0. reseact (esm 1.0.0), eqice and EqWeFiC (1.0.0/1.1.0) must move to 1.3.0 before they can use `solver.external` or an f32 choice.
- **A branch U14 built on.** U14 built on EarthSciAST's `fix/f59-mounted-leaf-precision` branch, which is now on `main`: Julia's and Go's `ModelVariable` carry `element_type`.
- **A spec clarification for U15.** esm-spec §4.3.1.1 point 4 forbids vectorized or kernel-merged recurrence evaluation. U15 needs the clarification that cells sharing a recurrence position are independent and may be batched, for the Julia native path and any GPU path.

**Bugs found while drafting, to file upstream:**
- Two inliner paths in EarthSciASTDiff are silently wrong (`inline.jl:125-140`; see U09).
- Bindings disagree on which events survive flatten (U06).
- EarthSciIO's `spec/registries.md` still calls the zarr reader v2-only.

## 14. Milestones

| | Deliverable | Gate |
|---|---|---|
| M0 | Spec skeleton: combinator semantics, run-config and plan schemas, the adjoint math per family. Repo scaffold and CI. | Schemas validate the three §4.4 examples |
| M1 | Core in both languages: ERK/SSP, Rosenbrock, SDIRK; PI control; `leaf`/`sequence`/`strang`/`subcycle`/`map`; batched block LU; tape; method adjoints. Julia on the SciMLBase interfaces (D33) with Krylov.jl and NonlinearSolve.jl (D32). | Conformance tiers 2–3 on toy problems, including the `ReverseDiffAdjoint` oracle per family |
| M2 | Planner v1: provenance, locality, DOF sets, band models, strategy rules, plan goldens; data-fed parameters planned and supplied, with every esm data-source feature through EarthSciAST and EarthSciIO providers and forcing epochs on one rank (D87) | Tier 1 on reseact-shaped fixtures; the M2 end-to-end cases, the data cases `data_decay`, `data_monthly` and `data_points` included (spec/toy-problems.md §4) |
| M3 | reseact forward, shared memory: shards, lane pools (per-cell dt), dynamic re-sharding, epochs at reseact's scale (forcing slices per lane; the epoch mechanism itself is M2's, D87); time-derivative documents for Rosenbrock leaves (D102); specified in [`../spec/partitioning.md`](/spec/partitioning/) | 24 h of CONUS reseact with the prototype's schedule and methods: the Rust run agrees with the Julia reference run (`dt_scope: global`) by the `cross_language` rule to $10^{-9}$ where the two take the same steps, and where they take different steps each is compared with a tight-tolerance Julia truth run, Rust passing if its error is at most twice Julia's (D108, spec/partitioning.md §9.5), and each implementation's **solve time** with `dt_scope: cell` is **at most 2,182 s**, the prototype's recorded native solve time (8 threads, same node type; build time reported, not gated); `dt_scope: cell` bitwise invariant to shard and thread count. Agreement with the prototype itself is reported, not gated (D96) |
| M4 | reseact adjoint: params, then u0, gridded emissions, forcing (needs U7, U8, U9 and, in Rust, U12); forward sensitivities with dt tangents in Julia (D36) | On reseact, 48 h of CONUS with `global` chemistry (D129): Julia's exact dot product against the frozen-tape forward-sensitivity tangent (D40), bitwise replay, and Rust agreeing with Julia to 1e-9 where steps agree, by D108's rule where they do not (D44, D272). D285 records partial results for parameters and the initial state on 2026-12-22. The gate remains unverified. The informational per-parameter comparison with the prototype is outstanding (D129 amends D16). |
| M4b | eqice on shared memory (D37): `solve` nodes (Newton–Krylov, Picard, PTC, bounded per D95), index-1 DAEs (D122), IMEX columns, PISM limits, maps; maps and limits as derived documents (D132), U9's `column_block` | Test F (31×31×61) against the C++ dumps |
| M5 | MPI: ranks, halo exchange, deterministic reductions, distributed I/O; multi-rank conformance in CI | reseact at 2×2.5° and 0.25° |
| M5g | Julia XLA GPU: kernel-layer lowering, one program per leaf step, lane pools at fixed capacity, in-node multi-GPU via XLA collectives, device checkpoints | reseact forward and adjoint on GPU match CPU to tolerance, in two configurations (D28): f64 state, and mixed (f32 transport state, 16-bit W, chemistry on CPU). Bitwise run-to-run on one device |
| M5b | Cross-rank lane migration for pointwise leaves (§7.6); f16/bf16 W and preconditioner storage with iterative refinement (§8) | Day/night load balance across ranks at 0.25°; refinement recovers f64 trajectories to tolerance |
| M6 | eqice at ice-sheet scale under MPI | Larger-domain eqice runs with the M5 determinism gates; D3b dot-product and consistent-initialization tests |
| M7 | EqWeFiC: SCM 24 h (f32, `every`/`frozen`/`bind_dt`), then `split_explicit` + HEVI once `grids/wrf_arw_c` exists; fire mesh | PLAN.md acceptance criteria |

## 15. Risks

1. **Two of everything (D1, D8).** The planner and MPI are the largest bodies of code, and both are written twice. Goldens keep them honest but do not halve the work. Fallback if planner effort threatens M3: the Rust runtime consumes Julia-produced plan artifacts until the Rust planner lands, with D8 as the end state (decisions §6).
2. **The adjoint math for DAEs and `split_explicit`** is the subtlest per-family work (BDF left v1 with D35). Rosenbrock adjoints in Rust depend on U8.
3. **The upstream critical path:**
   - U3 blocks tiles and MPI.
   - U7 and U9 block M4's forcing gradients.
   - U10's catch-up blocks every Rust band model, so it is a risk for M3.
   - Rust's M4 runs through six RFCs (U10 W0 → U7, U8, U9 → U12) while Julia's M4 can use the D38 fallback. If Rust slips, the Julia M4 gate stands on its own and Rust M4 is reported separately rather than holding the milestone (decisions §6).
   - Fifteen asks across three repos is a lot of upstream work. The minimal set for M3 is U4, U10 W0 and U3's lanes; U2 improves reseact's split but the locality-only split is what the prototype already runs.
4. **Rust tape performance at 3-D scale is unmeasured** against Julia native. Rust runs recurrences only on its slow interpreter (the fast tape falls back per rule, `tape/lower.rs:5179-5193`), so EqWeFiC's 3-D radiation sweeps in Rust would run there (U15, open question 3).
5. **Matching reseact's gradient.** The arithmetic order differs from Enzyme-on-step, so agreement will be at the roundoff-amplified level, not necessarily 1e-11.
6. **Lane-pool efficiency.** Compaction overhead and SIMD padding could eat into the per-cell dt gain at small shard sizes. Measure at CONUS before making `cell` the default for everything.
7. **Multi-GPU halos need a manual-SPMD spike.** Reactant has raw `sdy.manual_computation` and `collective_permute` builders but no wrapper. The fallback costs one program per stage for stencil leaves.
8. **The XLA GPU path inherits reseact's record:** minutes-long compiles (hours in pathological cases), Reactant miscompiles and buffer donation, and an XLA:CPU race. Kernel code shared between the native and traced paths may be slower in one of them.

## 16. Former defaults, now decided

The 2026-10-14 review added D31–D38 in [`decisions.md`](/decisions/): why the method families are in-house and what is borrowed; Krylov.jl, NonlinearSolve.jl and the SciMLBase interfaces in Julia; planner-emitted checkpoint schedules; the BDF/ARK/D3b scope cuts; forward sensitivities in v1; M4b before MPI; DifferentiationInterface for AD fallbacks.

Every default in the v0.1 draft was decided on 2026-10-13, as D16–D28 in [`decisions.md`](/decisions/):
- per-cell dt on lane pools for pointwise leaves;
- precision roles with f16/bf16;
- reject on domain violation;
- horizontal-only decomposition;
- Lie stencil → column → pointwise as the `auto` schedule;
- no continuous events in v1;
- no nesting for now;
- JSON run config with its own schema;
- Picard as a frozen-observed Jacobian;
- planner-added accumulators;
- the EarthSciIntegrator names;
- the M4 and M5g gates.
