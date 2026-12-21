# argument_behind_observed: expected plan contents

The model (`model.esm`, esm 2.4.0): one component `Col` over `lon × lev` = 3 × 4, with `lev_nodes` (5, the faces of `lev`). States `Col.c`, `Col.d`, `Col.e` and `Col.f` on `[lon, lev]`; the parameter `Col.P[lon, lev_nodes]`, varying by face and data-fed (from the static source `Faces`); the parameter `Col.Q[lon, lev_nodes]`, with `P`'s values and no data rule; the observeds `Col.A[lon, lev]` and `Col.B[lon, lev]`, both `faq(divz(M = P))`, and `Col.E[lon, lev]`, `faq(divz(M = Q))`. Two operator definitions in `Col.operators`: `divz(M) = M[i, k+1] - M[i, k]` (a face difference along `lev`) and `pick(X) = X[i, k]`. The equations:

- `D(c) = faq(-c[i,k] * pick(X = A))`;
- `D(d) = faq(-d[i,k] * B[i,k])`;
- `D(e) = faq(-e[i,k] * pick(X = E))`;
- `D(f) = faq(-f[i,k] * divz(M = Q))`.

It covers the bands behind an observed argument (spec/plan.md §5.2.2, D227). Both terms read `P` at the faces above and below their cell, through `divz` in their observed's definition. `Col.d`'s term reads `B` directly, so `B` is no argument variable, `P` is (a binding of `divz` in `B`'s definition), and its argument band `(d, P)` has offsets 0 and +1 along `lev`. `Col.c`'s term passes `A` to `pick`, so its argument variables are `A` and `P`. The argument probe makes both states and drops `A`'s definition, so its argument bands are `(c, A)` at offset 0 and nothing into `P`. Before D227 the term was therefore pointwise. Its behind variables are `{P}` (the parameter `A`'s definition reads), and the behind probe, with `P` the only new state and `A` keeping its definition, gives the behind band `(c, P)` with offsets 0 and +1: column. `Col.e` and `Col.f` read the constant `Q` the same two ways, through an observed passed to a reference and as a reference's own argument. Only data-fed parameters are argument or behind variables (D253): `Q` is neither, so `Col.e`'s only argument band is `(e, E)` at offset 0, `Col.f`'s term has none, and both are pointwise.

## reach

`axes` `{"horizontal": ["lon"], "vertical": "lev", "faces": {"lev_nodes": "lev"}}`; operators `opc`, `opd`, `ope` and `opf` (variables `Col.c`, `Col.d`, `Col.e` and `Col.f`); the schedule `sequence` [`opc` `SSPRK43`, `opd` `SSPRK43`, `ope` `SSPRK43`, `opf` `SSPRK43`] with default controls; `step` `{"dt": 300}`.

- **Terms.** Four, provenance `Col`, contribution 0, summand 0: `Col.c` and `Col.d`, both **column**; `Col.e` and `Col.f`, both **pointwise**.
- **`opc`**: locality `column`; `writes` `["Col.c"]`; `reads` `["Col.A", "Col.P", "Col.c"]`; `structure.class` `block_diagonal`, one band `(c, c)`; `structure.column` `{"axis": "lev", "faces": ["lev_nodes"], "kl": 0, "ku": 0}` (no band into a state it writes leaves the cell); its coupling (§5.2.4, D224) is pointwise, so it has `structure.block` with `vars` `["Col.c"]`, `ordering` `[1]`, `pattern` and `lu_pattern` `[[1, 1]]`; stiffness `nonstiff` from the run config; `depends_on_t` false; `linear_in_u` true.
- **`opd`**: the same with `Col.d` and `Col.B`: `reads` `["Col.B", "Col.P", "Col.d"]`.
- **`ope`**: locality `pointwise`; `writes` `["Col.e"]`; `reads` `["Col.E", "Col.Q", "Col.e"]`; no `forcing`.
- **`opf`**: locality `pointwise`; `writes` `["Col.f"]`; `reads` `["Col.Q", "Col.f"]`; no `forcing`.
- **Forcing.** `forcing` `{"Col.P": {"source": "Faces", "file_variable": "P", "cadence": "const", "records_per_sample": 1, "shape": ["lon", "lev_nodes"]}}`; `opc` and `opd` have `forcing` `["Col.P"]`.
- **Partition.** `ranks` and `tiles` `[1, 1]`; `halo` `{"lon": 0}`; `shards` `{"root.0": 1, "root.1": 1, "root.2": 1, "root.3": 1}`.
- **Validation.** `rhs_sum`; `non_empty` for `opc`, `opd`, `ope` and `opf`, all passed.
- **Derived documents.** `rhs` and `jacobian` for every operator; `opc`'s RHS carries `divz` and `pick`, and `opd`'s and `opf`'s carry `divz`. D250 evaluates `Col.E` in `derived/kept.esm`, which carries `divz`. The `ope` RHS carries `pick` and reads the kept `Col.E`, and so does the `ope` Jacobian (D267).
- **Warnings**: none.
