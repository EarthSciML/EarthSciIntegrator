# toy_column_imex: expected plan contents

The model (spec/toy-problems.md §1.12): states `Col.A` and `Col.B` over `x × lev` = 4 × 6. `D(A)` is the sum of
three `makearray` summands: vertical diffusion with zero flux (column), periodic upwind advection along `x`
(stencil) and the exchange `-(kf A - kb B)` (pointwise); `D(B)` is the exchange `kf A - kb B` (pointwise). `axes`
`{"horizontal": ["x"], "vertical": "lev"}`; `step.dt` 0.25 over `solver.time_span` 0–1.

**Operators**, by locality selectors: `vertical` (`{"class": "column"}`, writes `Col.A`, `structure.column`
`{"axis": "lev", "kl": 1, "ku": 1}`), `horizontal` (`{"class": "stencil"}`, writes `Col.A`, `structure.stencil`
footprint `[[-1], [0]]`, the seam read as offset −1), `chemistry` (`{"class": "pointwise"}`, writes
`Col.A` and `Col.B`). All three are linear in u and do not depend on t.

The planner changes nothing for D131: the runtimes build the leaf's `column` storage (operator-interface.md §4,
§8.3) from `structure.column.axis` and the right-hand-side documents' shapes.

## rodas4

A sequence of the `horizontal` leaf (SSPRK33, `dt` 0.05) and the `vertical` + `chemistry` leaf (Rodas4,
`linsolve` `{"banded": {}}` as given).

## trbdf2

As `rodas4`, with the `vertical` + `chemistry` leaf TRBDF2.

## imex

One IMEX Euler leaf over all three, `imex` implicit `vertical`, `chemistry` and explicit `horizontal`, `dt` 0.05,
`linsolve` `{"banded": {}}`.

## imex_default

As `imex` with `linsolve` omitted: the implicit part (`vertical`, column; `chemistry`, pointwise) resolves it to `{"banded": {}}` (D143), so the plan equals `imex`'s.

## stored

`model_stored.esm`: `model.esm` with a stored field `Col.S` (`D(S) = 0`, so `chemistry` owns its zero equation) that `A`'s vertical term reads at level 1, a band whose reach covers `lev`. `vertical` writes only `Col.A`, so the band into `Col.S` does not set its bandwidth: `column` `{"axis": "lev", "kl": 1, "ku": 1}` (D143), where counting it would give 5 and 5.
