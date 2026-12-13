# argument_behind_observed: expected plan contents

The model (`model.esm`, esm 2.4.0): one component `Col` over `lon × lev` = 3 × 4, with `lev_nodes` (5, the faces of `lev`). States `Col.c` and `Col.d` on `[lon, lev]`; the parameter `Col.P[lon, lev_nodes]`, varying by face; the observeds `Col.A[lon, lev]` and `Col.B[lon, lev]`, both `faq(divz(M = P))`. Two operator definitions in `Col.operators`: `divz(M) = M[i, k+1] - M[i, k]` (a face difference along `lev`) and `pick(X) = X[i, k]`. The equations:

- `D(c) = faq(-c[i,k] * pick(X = A))`;
- `D(d) = faq(-d[i,k] * B[i,k])`.

It covers the bands behind an observed argument (spec/plan.md §5.2.2, D227). Both terms read `P` at the faces above and below their cell, through `divz` in their observed's definition. `Col.d`'s term reads `B` directly, so `B` is no argument variable, `P` is (a binding of `divz` in `B`'s definition), and its argument band `(d, P)` has offsets 0 and +1 along `lev`. `Col.c`'s term passes `A` to `pick`, so its argument variables are `A` and `P`. The argument probe makes both states and drops `A`'s definition, so its argument bands are `(c, A)` at offset 0 and nothing into `P`. Before D227 the term was therefore pointwise. Its behind variables are `{P}` (the parameter `A`'s definition reads), and the behind probe, with `P` the only new state and `A` keeping its definition, gives the behind band `(c, P)` with offsets 0 and +1: column.

## reach

`axes` `{"horizontal": ["lon"], "vertical": "lev", "faces": {"lev_nodes": "lev"}}`; operators `opc` (variables `Col.c`) and `opd` (variables `Col.d`); the schedule `sequence` [`opc` `SSPRK43`, `opd` `SSPRK43`] with default controls; `step` `{"dt": 300}`.

- **Terms.** Two, provenance `Col`, contribution 0, summand 0: `Col.c` and `Col.d`, both **column**.
- **`opc`**: locality `column`; `writes` `["Col.c"]`; `reads` `["Col.A", "Col.P", "Col.c"]`; `structure.class` `block_diagonal`, one band `(c, c)`; `structure.column` `{"axis": "lev", "faces": ["lev_nodes"], "kl": 0, "ku": 0}` (no band into a state it writes leaves the cell); its coupling (§5.2.4, D224) is pointwise, so it has `structure.block` with `vars` `["Col.c"]`, `ordering` `[1]`, `pattern` and `lu_pattern` `[[1, 1]]`; stiffness `nonstiff` from the run config; `depends_on_t` false; `linear_in_u` true.
- **`opd`**: the same with `Col.d` and `Col.B`: `reads` `["Col.B", "Col.P", "Col.d"]`.
- **Partition.** `ranks` and `tiles` `[1, 1]`; `halo` `{"lon": 0}`; `shards` `{"root.0": 1, "root.1": 1}`.
- **Validation.** `rhs_sum`; `non_empty` for `opc` and `opd`, all passed.
- **Derived documents.** `rhs` and `jacobian` for both operators; `opc`'s right-hand-side document carries `divz` and `pick`, `opd`'s `divz`.
- **Warnings**: none.
