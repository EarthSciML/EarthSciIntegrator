# toy_column_staggered: expected plan contents

The model: one component `Col` over `x × lev` = 3 × 4, with `lev_nodes` (5) the faces of `lev` and `soil` (2) another
index set. `th` (`x × lev`) and `w` (`x × lev_nodes`) make a staggered pair: `D(th)[i,k] = -a (w[i,k+1] - w[i,k]) +
e q[i,k]`, `D(w)[i,k] = -b (th[i,k] - th[i,k-1]) - c w[i,k]` at the interior faces and `-c w[i,k]` at the bottom and
top faces. `q` (`x × lev`) relaxes to `th/100`, `Ts` (`x × soil`) to the lowest `th`, and the scalar `Tsk` to 2.
`axes` `{"horizontal": ["x"], "vertical": "lev", "faces": {"lev_nodes": "lev"}}`; `step.dt` 0.25 over
`solver.time_span` 0–1.

**Operators**, by `variables` selectors: `dyn` (writes `Col.th` and `Col.w`, reads `Col.q`; `{"class": "column"}`,
`structure.column` `{"axis": "lev", "faces": ["lev_nodes"], "kl": 1, "ku": 1}`) and `phys` (writes `Col.Ts`,
`Col.Tsk` and `Col.q`). `structure.column.faces` lists the face sets of the vertical axis (D153): the runtime's
column storage holds the states on a face set beside those on the axis.

The schedule runs `dyn` with `phys` frozen into it (D145), so `q`, `Ts` and `Tsk` are states of the leaf that only a
frozen operator writes: the runtime's `column` storage (operator-interface.md §4, D153) decouples them, solving
their rows of `W` (diagonal) before the columns, and keeps `dyn`'s couplings of `th` to `q`. `phys` is run only
frozen, so it has no Jacobian document (D151).

## trbdf2

One leaf, `dyn` with `frozen: ["phys"]`, TRBDF2 at `dt: "step"`, `linsolve` `{"banded": {}}`, `reltol` 1e-10,
`abstol` 1e-12.

## rodas4

As `trbdf2` with Rodas4, adaptive, `reltol` 1e-8, `abstol` 1e-10.

## linearized

As `trbdf2` with BackwardEuler and `implicit_solve: "linearized"` (D166): one linearly implicit step per macro step, `(I - hJ(u_n)) Δ = h f(u_n)`, with the banded W. The resolved leaf keeps `implicit_solve`. Run banded against `dense_lu` in both runtimes.
