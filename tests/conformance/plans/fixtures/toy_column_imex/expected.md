# toy_column_imex: expected plan contents

The model (spec/toy-problems.md §1.12): states `Col.A` and `Col.B` over `x × lev` = 4 × 6. `D(A)` is the sum of
three `makearray` summands: vertical diffusion with zero flux (column), periodic upwind advection along `x`
(stencil) and the exchange `-(kf A - kb B)` (pointwise); `D(B)` is the exchange `kf A - kb B` (pointwise). `axes`
`{"horizontal": ["x"], "vertical": "lev"}`; `step.dt` 0.25 over `solver.time_span` 0–1.

**Operators**, by locality selectors: `vertical` (`{"class": "column"}`, writes `Col.A`, `structure.column`
`{"axis": "lev", "kl": 1, "ku": 1}`), `horizontal` (`{"class": "stencil"}`, writes `Col.A`, `structure.stencil`
footprint `[[-1], [0]]`, the seam read as offset −1), `chemistry` (`{"class": "pointwise"}`, writes
`Col.A` and `Col.B`). All three are linear in u and do not depend on t.

**Schedules.** `rodas4` and `trbdf2`: a sequence of the `horizontal` leaf (SSPRK33, `dt` 0.05) and the
`vertical` + `chemistry` leaf (Rodas4 or TRBDF2, `linsolve` `{"banded": {}}` as given). `imex`: one IMEX Euler
leaf over all three, `imex` implicit `vertical`, `chemistry` and explicit `horizontal`, `dt` 0.05, `linsolve`
`{"banded": {}}`.

The planner changes nothing for D131: the runtimes build the leaf's `column` storage (operator-interface.md §4,
§8.3) from `structure.column.axis` and the right-hand-side documents' shapes.
