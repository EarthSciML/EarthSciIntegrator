# reseact_mini: expected plan contents

The model is the M3 toy `reseact_mini` (spec/toy-problems.md §5.1; `../../../toys/reseact_mini.esm`): states `Mini.NO2`, `Mini.NO`, `Mini.O3` over `lon × lat × lev` = 6 × 4 × 5 (120 cells, 360 DOFs), the data-fed parameter `Mini.TS[rec, lon, lat]` (two hourly records, `discrete`), and one equation per species whose right-hand side is the sum of a pointwise chemistry `faq`, a periodic upwind advection `makearray` along `lon`, and a column-mean `faq` along `lev`. Both cases give `axes` `{"horizontal": ["lon", "lat"], "vertical": "lev"}`, operators `transport` = locality `stencil` and `column`, `chemistry` = locality `pointwise`, the schedule `sequence` [`transport` `SSPRK43`, `chem` = `chemistry`], `step` `{"dt": 300, "hit": ["forcing_refresh", "output"]}` and `output.saveat` 1800. These goldens are written by the Julia planner (spec/plan.md §9); this file says what to check them against.

## Common to both cases

**Terms (§5.1).** Three per species, nine in all, provenance `Mini` (the model's own equation): for species X in canonical order (`Mini.NO`, `Mini.NO2`, `Mini.O3`), summand 0 the chemistry `faq` (pointwise), summand 1 the advection `makearray` (stencil, radius `lon` [1, 0], `lat` [0, 0]: the seam row reads cell 6, a periodic wrap, §5.2.3), summand 2 the column mean (column). The Rust planner of M2 plans the model with these localities (checked on a `TRBDF2`, `dt_scope: global` variant).

**Operators.** `chemistry`: pointwise, `writes` the three species, `forcing` `["Mini.TS"]`, `structure.class` `block_diagonal` with a 3-variable `block`, `depends_on_t` true (photolysis reads $t$, and the blend weight `w` reads $t$), `linear_in_u` false. `transport`: locality `stencil` (the coarsest of its terms' localities, stencil and column) with radius `{"lat": [0, 0], "lon": [1, 0]}` (the seam reads cell 6 from cell 1, a periodic wrap of reach 1), `structure.class` `general`, `structure.stencil.footprint` `[[-1, 0], [0, 0]]`, 18 bands, `depends_on_t` false, `linear_in_u` true, no `forcing`. `chemistry`: 9 bands.

**Forcing.** `forcing` lists `Mini.TS`: shape `["rec", "lon", "lat"]`, source `Met`, file variable `TS`, cadence `discrete`, `records_per_sample` 2.

**Partition.** `ranks` and `tiles` `[1, 1]`; `halo` `{"lat": 0, "lon": 1}`.

## cell

The chemistry leaf `chem` gives `Rosenbrock23`, `jacobian` `symbolic`, `linsolve` `{"block_lu": {"pivot": false}}`, `control` without `dt_scope`, and `partition` `{"shards": 4, "lanes": 8}`.

- **`dt_scope`** (§5.5.3, D97): the resolved `chem` control has `"dt_scope": "cell"` (pointwise, `block_diagonal` storage); the transport leaf's is `"global"`.
- **Partition** (§7.4): `shards` `{"chem": 4}`; `lanes` `{"chem": 8}`; no `reshard` key (no leaf has `shard` scope).
- **Derived documents** (§6.4, D102): besides the four `rhs` and `jacobian` documents, `derived/chemistry.time_derivative.esm`, kind `time_derivative`, operator `chemistry`. Its model `JacobianEval` holds one field `J_k` per time band of the chemistry's right-hand-side document, in equation order (the three species, each reading $t$ through the photolysis rate and through `Mini.w`'s blend); no transport time-derivative document (transport does not depend on $t$, and no Rosenbrock leaf advances it).
- **Validation** (§8.1): entries `rhs_sum`; `chemistry` `non_empty`; `transport` `non_empty`, sorted by `(operator, check)`. No `band_model` or `time_band_model` entry: the numerical checks run only with `validate: "full"`, which the goldens are planned with, and are reported in `plan.report.json` (D107, D188). The chemistry's band-value file carries `time_entries` per sample.

## shard

The chemistry leaf `chem` gives `TRBDF2`, `jacobian` `symbolic` (its `linsolve` resolves to `block_lu`, §5.5.3), `control.dt_scope` `"shard"`, and `partition` `{"shards": 3, "reshard": {"every": 2}}`.

- **`dt_scope`**: `"shard"` as given.
- **Partition**: `shards` `{"chem": 3}`; `reshard` `{"chem": {"every": 2}}`; no `lanes` key.
- **Derived documents**: the four `rhs` and `jacobian` documents only: `TRBDF2` is not a Rosenbrock method, so no time-derivative document.
- **Validation**: as at M2, no `time_band_model`.

## coupled

The chemistry is advanced by a `coupled` node `chem` (`TRBDF2`, `jacobian` `symbolic`, `control` without `dt_scope`, no `partition`) instead of a `leaf`.

- **`dt_scope`** (spec/partitioning.md §2.1, D97): `"global"`. A `coupled` node is never sharded, so the pointwise `cell` default does not apply to it, although its operator's storage is `block_diagonal`.
- **Partition** (§7.4): `shards` `{}` (a `coupled` node gets no entry); no `lanes` and no `reshard` key.
- **Derived documents**: the four `rhs` and `jacobian` documents only (`TRBDF2` is not a Rosenbrock method).

## coupled_rosenbrock

As `coupled`, with `alg` `Rosenbrock23`.

- **`dt_scope`**: `"global"`, as for `coupled`.
- **Partition**: `shards` `{}`; no `lanes` and no `reshard` key.
- **Derived documents** (§6.7, D102): besides the four `rhs` and `jacobian` documents, `derived/chemistry.time_derivative.esm`, the same document as in `cell`: §6.7 asks for one for every operator that depends on $t$ and that a `leaf` or `coupled` node advances with a Rosenbrock method. The chemistry's `structure` gains `time_bands`.

## adjoint_params

The chemistry leaf `chem` gives `TRBDF2`, `jacobian` `symbolic`, `control.dt_scope` `"global"`; the run config has `adjoint` with functional the mean of `Mini.O3` at the final time and `wrt` `["u0", "params:*"]` (M4).

- **Derived documents** (§6.6): besides the four `rhs` and `jacobian` documents, `derived/chemistry.vjp.esm` and `derived/transport.vjp.esm`, kind `vjp`: EarthSciASTDiff's `vjp` product on the parameters axis of each operator's right-hand-side document, restricted to the parameters `adjoint.wrt` names (every scalar parameter here), model `VjpEval`, one cotangent input per state (`_lam_Mini_NO`, `_lam_Mini_NO2`, `_lam_Mini_O3`) and one output per parameter, `_vjp_<name>` (a parameter the operator does not read has an output that is zero).
- **State product** (§6.6): the transport leaf is explicit, so `transport` also gets `derived/transport.vjp_u.esm`, entry `vjp_u` with an input and an output per state, in every `adjoint_*` case. The chemistry leaf is implicit or Rosenbrock and gets none.
- **Operators.** Each entry gains `vjp`: `lam` maps each state to its input, `vjp` each parameter to its output: `Mini.dtrec`, `Mini.dx`, `Mini.e0`, `Mini.j0`, `Mini.k0`, `Mini.kmix`, `Mini.omega`, `Mini.u`, `Mini.vd`. Neither the data-fed `Mini.TS` nor any array parameter is a column (`params:` matches scalars only).
- **`checkpoint_schedule`** `{"kind": "all", "macro_steps": 0}` (§7.6).

## adjoint_fields

The model is `../../../toys/reseact_mini_fields.esm` (spec/toy-problems.md §5.1 with the NO source scaled by the emission-scale field `Mini.escale[lon, lat]`, default 1); the schedule as `adjoint_params`, with `wrt` `["u0", "params:*", "fields:Mini.escale"]` (M4, gridded fields).

- **Derived documents**: as `adjoint_params`. The chemistry's `vjp` product has an output `_vjp_Mini_escale` over `[lon, lat]`, the field's cotangent; a runtime built with the field as an input (Julia `plan_problem(...; fields = ["Mini.escale"])`, Rust `DataOptions::fields`) accumulates it per element. The plan itself does not say which array parameters are fields: `fields:` is matched against the model's array parameters (spec/plan.md §7.6).

## adjoint_rosenbrock

The `chem` leaf uses `Rosenbrock23` with global step control and symbolic Jacobians. The functional is the final mean of `Mini.O3`, differentiated with respect to `u0` and the scalar parameters as in `adjoint_params`.

The chemistry operator adds `time_derivative`, `hess_u`, `hess_p`, `ft_vjp_u` and `ft_vjp_p` documents alongside its `vjp`. The transport operator still adds only `vjp` and `vjp_u` to its right-hand-side and Jacobian documents. The checkpoint schedule is `{"kind": "all", "macro_steps": 0}`.

## adjoint_forcing

The schedule and functional match `adjoint_params`, with `wrt` set to `["u0", "forcing:Mini.TS"]` (D286). Only chemistry reads the two-record surface temperature `Mini.TS`, so only chemistry adds a forcing product, `derived/chemistry.vjp_forcing.esm`. Neither operator adds a scalar-parameter `vjp`; transport has its `vjp_u`.

## adjoint_forcing_rosenbrock

As in `adjoint_rosenbrock`, the `chem` leaf uses `Rosenbrock23`. The additional `wrt` pattern `forcing:Mini.*` matches `Mini.TS`. Chemistry adds `vjp_forcing`, `hess_forcing` and `ft_vjp_forcing` alongside its existing products. Transport retains its scalar-parameter `vjp` and its `vjp_u` and adds no forcing products.
