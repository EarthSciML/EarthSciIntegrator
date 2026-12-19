# section_blocks: expected plan contents

The phase-joint toy (spec/toy-problems.md §1.9: water `w` and two solids `s ≥ 0` in equilibrium with two salts of totals `T1`, `T2`) in each of four size sections `sec` of each of two cells (D256). Nothing couples two sections or two cells, so each (cell, section) is a block of three unknowns. In section (c, q), with `T1 > T2`: `w = T2`, `s = (T1 − T2, 0)`; else `w = (T1 + T2)/2`, `s = (0, 0)`.

**Operator `phase`.** kind `algebraic`, locality `pointwise`, coupling `pointwise`, a `cell_block` structure with `"cell_axes": ["cell", "sec"]` (the horizontal axis `cell`, then `sec`, which `w` and `s` both have once and along which no band couples; `salt`, which `w` lacks, is not added): eight blocks of three elements, `w` and `s` at salts 1 and 2 within each cell. `linsolve` resolves to `block_lu`.

## newton_block

The solve node (`newton` `{"shift": 1}` (D235; without the shift Newton does not converge from the start), `linesearch` `backtracking`, `converged.residual` 1e-12, `maxiter` 50, `step_scope` `"block"`, `warm_start` `initial`): each block converges on its own (spec/methods.md §15.2).

## newton_global

As `newton_block` without `step_scope` (the default, `global`): no `step_scope` key in the plan.

## ptc_block

The solve node with `ptc` `{"dt0": 0.1, "growth": 2}`, `step_scope` `"block"`, `converged.residual` 1e-12, `maxiter` 2000.

**Derived.** phase.jacobian.esm, phase.residual.esm (and the frozen documents a plan gives a solved operator) in every case.
