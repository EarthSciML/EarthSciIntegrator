---
title: "observed_program"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `ObservedDocument` | `earthsci_integrator_planner::numeric::Program` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct ObservedDocument
ObservedDocument(built::EarthSciIntegrator.BuiltDocument, names::Vector{String})
ObservedDocument(built, names)
ObservedDocument(doc::AbstractDict, L::EarthSciIntegrator.DofLayout, time; base_path)
```

```julia
ObservedDocument(doc, L, time; base_path = nothing)
```

The document `doc` (a JSON object) built (`build_document`) from
[`observed_document`](/generated/api/ref/observed_document)`(doc)` for the DOF layout `L`, so that
[`observed_values`](/generated/api/ref/observed_values) reads every observed of its flattened model
without making the observed a state; `L` is empty for a document with no
states (an algebraic assembly). Its right-hand side over `L` is the
document's own. `names[k]` is the `k`-th observed's flattened name, in
code-point order. A document with file-relative references
(`operator_imports`, subsystem `ref`s) read from memory resolves them
against `base_path`, the directory of the file it was read from
(`load_wire`). The Rust planner's `numeric::Program::with_observed`
(`with_observed_at` given a base path).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/planner/evaluate.jl#L664)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct Program {
    /* private fields */
}

impl Program { pub fn new<'a>(input: impl Into<ProblemInput<'a>>, tspan: (f64, f64), dofs: &Dofs) -> Result<Program, String> }

impl Program { pub fn with_initial_state(info: &ModelInfo, doc: &Value, tspan: (f64, f64), dofs: &Dofs) -> Result<(Program, Vec<f64>), String> }

impl Program { pub fn from_program(prog: RhsProgram, dofs: &Dofs) -> Result<Program, String> }

impl Program { pub fn with_document_threads(self, threads: DocumentThreads) -> Program }

impl Program { pub fn standing_for(&self, stand_in: &str, state: &str, dofs: &Dofs) -> Result<Program, String> }

impl Program { pub fn document_threads(&self) -> &DocumentThreads }

impl Program { pub fn with_observed(doc: &Value, tspan: (f64, f64), dofs: &Dofs) -> Result<Program, String> }

impl Program { pub fn with_observed_at(doc: &Value, base_path: Option<&Path>, tspan: (f64, f64), dofs: &Dofs) -> Result<Program, String> }

impl Program { pub fn observed_names(&self) -> impl Iterator<Item = &str> }

impl Program { pub fn observed(&self, u: &[f64], p: &[f64], t: f64, forcing: Option<&Forcing>) -> Result<BTreeMap<String, Vec<f64>>, String> }

impl Program { pub fn program(&self) -> &RhsProgram }

impl Program { pub fn state_map(&self) -> &[(usize, usize, usize)] }

impl Program { pub fn default_parameters(&self) -> &[f64] }

impl Program { pub fn block_range(&self, name: &str) -> Option<(usize, usize)> }

impl Program { pub fn cell_program(&self, sets: &[String], capacity: usize) -> Result<CellProgram, String> }

impl Program { pub fn cell_runs(&self, entries: &[(usize, usize, usize)], sets: &[String], cell: &[i32]) -> Option<Vec<(usize, usize, usize)>> }

impl Program { pub fn cell_scratch(&self, cp: &CellProgram) -> CellScratch }

impl Program { pub fn eval_cells_with<R>(&self, s: &mut CellScratch, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, t: f64, fs: &ForcingSet, cells: &[i32], g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_cells_with_extra<R>(&self, s: &mut CellScratch, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, t: f64, fs: &ForcingSet, extra: &[(usize, &[f64])], cells: &[i32], g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_cells_by<R>(&self, s: &mut CellScratch, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, extra: &[(usize, &[f64])], cells: &[i32], eval: impl FnOnce(&[f64], &[f64], &mut [f64]) -> Result<(), String>, g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn read_slots(&self) -> impl Iterator<Item = (usize, usize)> + '_ }

impl Program { pub fn forcing_slot_names(&self) -> Vec<&str> }

impl Program { pub fn forcing_set(&self, f: &Forcing) -> Result<ForcingSet, String> }

impl Program { pub fn validate_array_parameter(&self, name: &str, len: usize) -> Result<bool, String> }

impl Program { pub fn set_array_parameter(&self, name: &str, values: &Arc<[f64]>) -> Result<bool, String> }

impl Program { pub fn eval_with<R>(&self, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, t: f64, forcing: &Forcing, g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_with_set<R>(&self, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, t: f64, fs: &ForcingSet, g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_with_extra<R>(&self, u: impl Fn(usize) -> f64, p: impl Fn(usize) -> f64, t: f64, fs: &ForcingSet, extra: &[(usize, &[f64])], g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_slice_with_extra<R>(&self, u: &[f64], p: impl Fn(usize) -> f64, t: f64, fs: &ForcingSet, extra: &[(usize, &[f64])], g: impl FnOnce(&[f64]) -> R) -> Result<R, String> }

impl Program { pub fn eval_extra(&self, dofs: &Dofs, u: &[f64], t: f64, forcing: &Forcing, extra: &[(usize, &[f64])]) -> Result<Vec<f64>, String> }

impl Program { pub fn eval(&self, dofs: &Dofs, u: &[f64], t: f64, forcing: &Forcing) -> Result<Vec<f64>, String> }

impl Program { pub fn summand_magnitudes(&self, dofs: &Dofs, vars: &[&str], u: &[f64], t: f64, forcing: &Forcing) -> Result<Vec<f64>, String> }

impl Program { pub fn block<'v>(&self, v: &'v [f64], name: &str) -> Option<&'v [f64]> }
```

A document's right-hand side, compiled by EarthSciAST (`rhs_program`),
with the permutation between its own state layout and the canonical
order. It may be evaluated from several threads at once: each takes a
workspace from a pool (an `RhsWorkspace` is not `Sync`). Its
whole-domain evaluations run on up to its `DocumentThreads` budget.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/rust/earthsci-integrator-planner/src/numeric.rs#L828) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/numeric/struct.Program.html)

</div>

</div>
