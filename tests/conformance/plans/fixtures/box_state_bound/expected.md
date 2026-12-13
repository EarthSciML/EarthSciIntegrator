# box_state_bound: expected plan contents

spec/toy-problems.md §1.8's bounded box (`0 <= Box.z <= Box.zcap`) beside a decaying state `Box.x` (`x' = -x`, `x(0) = 1`), with an upper bound that reads the state and not the unknowns (D171): `zcap = zmax (1 + x)`, `zmax = (0.25, 10)`. After the forward-Euler leaf `x = 0`, so at the state the solve sees the cap is `(0.25, 10)` and the solution is `z = (0.25, 0)`, `z[1]` at its upper bound and `z[2]` at its lower one. Evaluated at the run's start the cap would be `(0.5, 20)` and `z = (0.5, 0)`.

**Operator `box`.** kind `algebraic`, locality `global`, `bounds` `{"Box.z": {"lb": 0, "ub": "Box.zcap"}}`, `frozen` `["Box.zcap"]` (the bound observed, spec/plan.md §6.5), so `box` has a `frozen_residual` document. **Operator `decay`.** kind `rhs`, one term of `Box.x`.

## state_bound

The root sequence is the ForwardEuler leaf on `decay` (`dt` `step`, `dt_scope` `global`), then the solve node on `box` (`ptc` `{"dt0": 1, "growth": "uncapped"}`, `converged.residual` 1e-12, `maxiter` 200, `linsolve` `dense_lu`, `warm_start` `previous`). No `adjoint`, so no `frozen_vjp` document. Under D125 this was `unsupported_bound_reference`; with `adjoint` it still is (refusal fixture `unsupported-bound-reference`).

**Derived.** box.frozen_residual.esm, box.jacobian.esm, box.residual.esm, decay.jacobian.esm, decay.rhs.esm
