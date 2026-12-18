# box_relax: expected plan contents

A toy of MOSAIC's MESA for the `relax` method (D173, spec/methods.md §15.9). In each of three cells a solid `Salt.E` (`lb` 0) exchanges with a liquid `L = T - E`, saturation `S = L/K`, rate `g = S - 1` (the constraint `0 ~ g`). The equilibrium is `E = max(T - K, 0)`: `(6, 0, 9.9)` for `T = (10, 1, 10)`, `K = (4, 2, 0.1)`. The solve starts from the guess `E0 = (0, 0.005, 0)` (`warm_start` `initial`, D167).

**Operator `salt`.** kind `algebraic`, locality `pointwise`, a block structure of one element per cell (`block_diagonal`), so `linsolve` resolves to `block_lu` (unused by `relax`) and each cell is a block that stops on its own. `bounds` `{"Salt.E": {"lb": 0}}`. `frozen` `["Salt.L", "Salt.phi", "Salt.small", "Salt.full"]`: the relax observeds in the order capacity, measure, snap, stop (spec/plan.md §6.5), none read by the residual and all reading the unknown, so `salt` has a `frozen_residual` document. A `relax` node solves `salt`, so that document also gives the residual, `D(Salt.E) = g`, and the plan entry has `"frozen_gives_residual": true` (spec/plan.md §6.5, D245): a pass evaluates one document.

## relax

The solve node with `relax` as written (`capacity` `Salt.L`, `measure` `Salt.phi`, `snap` `Salt.small`, `stop` `Salt.full`), `converged.residual` 0.01, `maxiter` 80, no `linesearch`, no `on_maxiter`. At run time cell 2 snaps to 0 on the first pass and stops there (its measure is then 0), cell 3 stops on pass 4 when its solid passes 98% of its total (`E = 9.933`), and cell 1 on pass 9 when `|phi| <= 0.01` (`E = 6.02322...`): the solve converges with 9 iterations.

## relax_accept

As `relax` with `maxiter` 3 and `on_maxiter` `"accept"`, written as given: three passes leave cells 1 and 3 unstopped, and the solve keeps the third pass's iterate, `E = (8.98667, 0, 9.933)`, with 3 iterations.

**Derived.** salt.frozen_residual.esm, salt.jacobian.esm, salt.residual.esm in both cases.
