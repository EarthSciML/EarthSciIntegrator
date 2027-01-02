---
title: "operator"
description: "Stable type · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| not exported | `operator::Operator` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub trait Operator<T: Scalar>: Send + Sync {
    fn name(&self) -> &str;
    fn structure(&self) -> Structure;
    fn depends_on_t(&self) -> bool;
    fn linear_in_u(&self) -> bool;
    fn writes(&self) -> Vec<usize>;
    fn writes_among(&self, dofs: &[usize]) -> Vec<usize>;
    fn reads(&self) -> Option<Vec<usize>>;
    fn locality_class(&self) -> Option<&str>;
    fn column_over(&self, dofs: &[usize]) -> Option<ColumnOver>;
    fn column_variables(&self, dofs: &[usize]) -> Option<ColumnVariables>;
    fn cell_axes(&self) -> Option<Option<Vec<String>>>;
    fn residual_is_cell_local(&self, _sets: &[String]) -> bool;
    fn evaluates_at_cells(&self, sets: &[String]) -> bool;
    fn cells_over(&self, dofs: &[usize], axes: &[String]) -> Option<Vec<usize>>;
    fn band_entries(&self) -> Vec<(usize, usize)>;
    fn structure_over(&self, dofs: &[usize], n_model: usize) -> Result<Structure, String>;
    fn forcing_refresh_times(&self) -> Vec<f64>;
    fn provides_jac_over(&self, _dofs: &[usize]) -> bool;
    fn provides(&self, call: Call) -> bool;
    fn fault(&self) -> Option<String>;
    fn fixed_parameters(&self) -> &[(usize, f64, String)];
    fn as_any(&self) -> Option<&dyn Any>;
    fn switches(&self) -> Vec<usize>;
    fn switch_zero_sides(&self) -> Vec<(usize, i8)>;
    fn switch_state_free(&self) -> Vec<(usize, bool)>;
    fn switching(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64);
    fn holds(&self) -> bool;
    fn hold(&self, _u: &[T], _p: &[f64], _t: f64);
    fn hold_for(&self, _calls: &[Call], u: &[T], p: &[f64], t: f64);
    fn visit_held_key(&self, _calls: &[Call], _visit: &mut dyn FnMut(&[f64]) -> bool) -> bool;
    fn held_reads(&self, _calls: &[Call], _visit: &mut dyn FnMut(&str, Option<&[usize]>)) -> bool;
    fn prepare_held(&self, _sets: &[String], _calls: &[Call]);
    fn hold_first_inputs(&self) -> Option<&[String]>;
    fn zero_held(&self, _names: &[String]) -> Result<(), Error>;
    fn lags(&self) -> bool;
    fn carries(&self) -> bool;
    fn lag(&self, _u: &[T], _p: &[f64], _t: f64, _first: bool);
    fn carry(&self, _u: &[T], _p: &[f64], _t: f64);
    fn averaged(&self) -> &[String];
    fn accumulate(&self, _u: &[T], _p: &[f64], _t: f64);
    fn average(&self, _m: usize);
    fn started(&self) -> &[String];
    fn start_step(&self, _u: &[T], _p: &[f64], _t: f64);
    fn unlocated_switching(&self) -> bool;
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64);
    fn jvp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, v: &[T]);
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]);
    fn state_product(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]);
    fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]);
    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64);
    fn jac_entries_in(&self, dofs: &[usize], selection: &EntrySelection, u: &[T], p: &[f64], t: f64, f: &mut dyn FnMut(usize, usize, T));
    fn jac_entries(&self, dofs: &[usize], u: &[T], p: &[f64], t: f64, f: &mut dyn FnMut(usize, usize, T));
    fn jac_over(&self, out: &mut MatrixStorage<T>, dofs: &[usize], u: &[T], p: &[f64], t: f64, scratch: &mut JacOverScratch<T>);
    fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64);
    fn hess_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]);
    fn hess_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]);
    fn ft_vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, nu: &[T]);
    fn ft_vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, nu: &[T]);
    fn forcing_active(&self) -> bool;
    fn forcing_cotangent(&self, kind: ForcingKind, u: &[T], p: &[f64], t: f64, x: &[&[T]]);
}
```

An additive term operator `f_k(u, p, t)` (§1, §3).

`rhs`, `jvp_u` and `vjp_u` are required. The others have default bodies
that panic; an operator that implements one says so in
`provides`, and a leaf that needs a call its
operators do not provide is refused when it is built.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/rust/earthsci-integrator/src/operator.rs#L273) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/operator/trait.Operator.html)

</div>

</div>
