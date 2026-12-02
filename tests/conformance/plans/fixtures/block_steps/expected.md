# block_steps: expected plan contents

Two independent cells solved by one solve node (D172): `Pair.z[1]` with `atan(z) = 0` from 3, `Pair.z[2]` with `exp(z) = 100` from 0 (the guess `Pair.z0`, D167). The roots are `z = (0, ln 100)`.

**Operator `pair`.** kind `algebraic`, locality `pointwise`, a block structure of one element per cell (`block_diagonal`), so `linsolve` resolves to `block_lu` (spec/plan.md §5.5.3) and each cell is a block of the solve's linear systems.

## newton_global

The solve node (`newton` `{}`, `linesearch` `backtracking`, `converged.residual` 1e-12, `maxiter` 50, `warm_start` `initial`), no `step_scope` (the default, `global`): no `step_scope` key in the plan.

## newton_block

As `newton_global` with `step_scope` `"block"`, written as given.

## ptc_block

The solve node with `ptc` `{"dt0": 1, "growth": 2}`, `step_scope` `"block"`, `converged.residual` 1e-12, `maxiter` 200.

**Derived.** pair.jacobian.esm, pair.residual.esm in every case.
