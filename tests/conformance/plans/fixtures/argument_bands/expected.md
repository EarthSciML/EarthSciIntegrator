# argument_bands: expected plan contents

The model (`model.esm`, esm 2.4.0): one component `Col` over `lon × lat × lev` = 5 × 3 × 4 (60 cells), with two more index sets, `lev_nodes` (5, the faces of `lev`) and `src` (2, no axis). States `Col.c` and `Col.d` on `[lon, lat, lev]`; parameters `Col.kc`, `Col.kd`, `Col.u`, `Col.q[lon, lat, lev]`, `Col.Mz[lon, lat, lev_nodes]` (data-fed, from the static source `Fluxes`) and `Col.E[lon, lat, src]`; the observed `Col.Fx[lon, lat, lev] = u * q[i, j, k]`. Three operator definitions in `Col.operators`: `divz(M) = M[i, j, k+1] - M[i, j, k]` (a face difference along `lev`), `ddx(F, a, b) = F[a, j, k] - F[b, j, k]`, and `regrid(E) = Σ_s E[i, j, s]` (a sum over `src`). The equations:

- `D(c) = faq(-c[i,j,k] * divz(M = Mz)) + faq(regrid(E = E)) + faq(-kc * c[i,j,k])`;
- `D(d) = makearray(i ∈ 2..5: -ddx(F = Fx, a = i, b = i - 1); i = 1: -ddx(F = Fx, a = 1, b = 5)) + faq(-kd * d[i,j,k])`.

It covers argument bands and face sets (spec/plan.md §5.2.1–§5.2.3, D105, D123), and the coupling that `structure.block` reads (§5.2.4, D224). No term's state bands reach beyond its cell: `c`'s summand 0 reads `c` at the cell, and `d`'s summand 0 reads no state. Their argument variables are `Col.Mz` and `Col.Fx` (`Mz` counts because it is data-fed: a constant parameter is no argument variable, D253): `Mz` read at the face above and the face below the cell, `Fx` one cell upwind along `lon`, wrapping at the seam. `Col.E` is a constant parameter, so D253 excludes it from the argument probe and the `regrid` term stays pointwise. Both cases give `axes` `{"horizontal": ["lon", "lat"], "vertical": "lev"}`, operators `transport` = locality `stencil` and `column`, `chemistry` = locality `pointwise`, the schedule `sequence` [`transport` `SSPRK43`, `chemistry` `Tsit5`] with default controls, and `step` `{"dt": 300}`; they differ only in `axes.faces`.

## Common to both cases

**Terms (§5.1).** Five, provenance `Col`, contribution 0: `Col.c` summands 0, 1, 2 and `Col.d` summands 0, 1. `Col.c` summands 1 and 2 and `Col.d` summand 1 are pointwise; `Col.d` summand 0 is stencil with radius `lon` [1, 0], `lat` [0, 0] (the argument band `(d, Fx)` has offset −1 on `lon`, and the seam row's 5 reduces to −1).

**Operators.** `transport`: locality `stencil`, radius `{"lat": [0, 0], "lon": [1, 0]}`, `structure.stencil.footprint` `[[-1, 0], [0, 0]]` (from the argument bands), stiffness `nonstiff` from the run config, `depends_on_t` false, `linear_in_u` true. `chemistry`: locality `pointwise`, `writes` `["Col.c", "Col.d"]`, `structure.class` `block_diagonal` with block `vars` `["Col.c", "Col.d"]`, `pattern` `[[1, 1], [2, 2]]`.

**Forcing.** `forcing` `{"Col.Mz": {"source": "Fluxes", "file_variable": "Mz", "cadence": "const", "records_per_sample": 1, "shape": ["lon", "lat", "lev_nodes"]}}`; the operator holding `Col.c` summand 0 has `forcing` `["Col.Mz"]`.

**Partition.** `ranks` and `tiles` `[1, 1]`; `halo` `{"lat": 0, "lon": 1}`; `shards` `{"root.1": 1}` (the pointwise `Tsit5` leaf has `dt_scope` `cell`).

**Validation.** `rhs_sum`; `non_empty` for `chemistry` and `transport`, all passed (no `band_model` entry, D188).

**Derived documents.** `rhs` and `jacobian` for both operators. Every document declares the five index sets. D250 evaluates the parameter-only observed `Col.Fx` in `derived/kept.esm` and supplies it to the transport RHS. The operator references stay references: each right-hand-side document carries in `Col.operators` the definitions its terms reach.

## faces

`axes.faces` is `{"lev_nodes": "lev"}`: `Mz`'s `lev_nodes` dimension pairs with the row's `lev`, so `M[i, j, k+1]` is offset +1 and `Col.c` summand 0 is **column**, although its state bands are pointwise.

- **`transport`** holds `Col.c` summand 0 (column) and `Col.d` summand 0 (stencil); `writes` `["Col.c", "Col.d"]`; `reads` `["Col.Fx", "Col.Mz", "Col.c", "Col.q", "Col.u"]`; `structure.class` `block_diagonal`, one band `(c, c)` (its state bands; the argument bands are not structure bands). Its coupling (spec/plan.md §5.2.4, D224), the class of its terms' state bands alone, is pointwise, so it has `structure.block` with `vars` `["Col.c"]`, `ordering` `[1]`, `pattern` and `lu_pattern` `[[1, 1]]`, although its locality is stencil: the argument bands read `Mz` and `Fx` at other cells, values no step of `transport` changes, so its Jacobian joins no two cells.
- **`chemistry`** holds `Col.c` summands 1, 2 and `Col.d` summand 1; `reads` `["Col.E", "Col.c", "Col.d", "Col.kc", "Col.kd"]`. Its right-hand-side document carries `regrid`; transport's carries `ddx` and `divz`.
- **Warnings** (`plan.report.json`): none.

## nofaces

No `axes.faces`: `lev_nodes` is an other axis, which an argument band's dimensions do not reach (§5.2.3), so `Col.c` summand 0 is **pointwise** and goes to `chemistry`.

- **`transport`** holds `Col.d` summand 0 only; `writes` `["Col.d"]`; `reads` `["Col.Fx", "Col.q", "Col.u"]`; `structure.class` `empty` (no state bands) with the footprint above. Its right-hand-side document carries `ddx`; its Jacobian document has no band field.
- **`chemistry`** holds `Col.c` summands 0, 1, 2 and `Col.d` summand 1; `reads` `["Col.E", "Col.Mz", "Col.c", "Col.d", "Col.kc", "Col.kd"]`. Its right-hand-side document carries `divz` and `regrid`.
- **Warnings** (`plan.report.json`, `nofaces.expected-warnings.json`): one, `likely_face_set` for `lev_nodes` (5 elements) and axis `lev` (4).
