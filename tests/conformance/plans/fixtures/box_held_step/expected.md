# box_held_step: expected plan contents

A bounded box `0 ~ b - A z`, `A = ((2, 1), (3, 1))`, `b = (-0.25, 0.24)`, with `0 <= Box.z <= Box.zcap` beside a decaying state `Box.x` (`x' = -x`, `x(0) = 1`), the upper bound reading the state and not the unknowns (D171): `zcap = zmax (1 + x)`, `zmax = (10, 0.18)`. After the forward-Euler leaf `x = 0`, so at the state the solve sees the cap is `(10, 0.18)` and the solution is `z = (0, 0.18)`, `z[1]` at its lower bound (`g_1 = -0.43`) and `z[2]` at its upper one (`g_2 = 0.06`). Evaluated at the run's start the cap would be `(20, 0.36)` and `z = (0, 0.24)`.

The runtime check (D223): from `z = 0`, `z[1]` is held at its lower bound by an outward rate at every pseudo-time step, its row of the system the identity's; the row-scaled LU pivots on row 2 (`A`'s column 1), and at the seventh step the solved `s_1` is `4.6e-18`, not zero. Set to zero, `z[2]` reaches its cap at step 8 and the solve converges; left in, `z[1]` leaves its bound, the next step (with `z[1]` free and a pseudo-time step of 3.5) throws the iterate to `z = (10, 0)`, and the attempt does not converge in 200 steps.

**Operator `box`.** kind `algebraic`, locality `global`, `bounds` `{"Box.z": {"lb": 0, "ub": "Box.zcap"}}`, `frozen` `["Box.zcap"]` (the bound observed, spec/plan.md §6.5), so `box` has a `frozen_residual` document. **Operator `decay`.** kind `rhs`, one term of `Box.x`.

## held_step

The root sequence is the ForwardEuler leaf on `decay` (`dt` `step`, `dt_scope` `global`), then the solve node on `box` (`ptc` `{"dt0": 0.1, "growth": "uncapped"}`, `converged.residual` 1e-12, `maxiter` 200, `linsolve` `dense_lu`, `warm_start` `previous`). No `adjoint`, so no `frozen_vjp` document.

**Derived.** box.frozen_residual.esm, box.jacobian.esm, box.residual.esm, decay.jacobian.esm, decay.rhs.esm
