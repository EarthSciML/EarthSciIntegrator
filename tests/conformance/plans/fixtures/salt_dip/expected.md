# salt_dip: expected plan contents

Two independent cells solved by one solve node (D313): `Salt.z`, bounded by 0 and `Salt.h`, with the residual the logarithm of ammonium bisulfate's saturation ratio along the salt's own amount, a fit of two dry aerosol sections of real columns. The stable root nearest no solid is `z = (0.12722830699125282, 0.14639355366290574)`; cell 1 has two more, 0.13607042035360478 (unstable) and 0.14612479980035653, and cell 2 a local minimum of the residual, 0.063 at 0.94 of the box, that holds no root.

**Operator `salt`.** kind `algebraic`, locality `pointwise`, a block structure of one element per cell (`block_diagonal`), so `linsolve` resolves to `block_lu` (spec/plan.md §5.5.3) and each cell is a block of the solve's linear systems.

## newton

The solve node (`newton` `{}`, `linesearch` `backtracking`, `scale` 1e-3, `step_scope` `"block"`, `converged.residual` 1e-10, `maxiter` 200, `warm_start` `initial`).

## step_limit

As `newton` with `ptc` in its place: `dt0` 1e-3 and `growth` 2, the defaults, and `step_limit` 0.0625, as given; no `linesearch` in effect.

**Derived.** salt.jacobian.esm, salt.residual.esm in every case.
