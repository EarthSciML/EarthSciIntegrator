# box_state_scale: expected plan contents

spec/toy-problems.md §1.8's bounded box (`Box.z >= 0`, no upper bound) beside a decaying state `Box.x` (`x' = -x`, `x(0) = 1`), with solve scales that read the state and not the unknowns (D169). The solution is `z = (0.5, 0)`.

**Operator `box`.** kind `algebraic`, pointwise, `bounds` `{"Box.z": {"lb": 0}}`. **Operator `decay`.** kind `rhs`, one term of `Box.x`.

## state_scale

`frozen`: `["Box.zscale"]` (the scale observed, spec/plan.md §6.5), so `box` has a `frozen_residual` document. The root sequence is the ForwardEuler leaf on `decay` (`dt` `step`, `dt_scope` `global`), then the solve node on `box` (`ptc` `{"dt0": 1, "growth": "uncapped"}`, `scale` `{"Box.z": "Box.zscale"}`, `converged.residual` 1e-12, `maxiter` 200). Under D125 this was `solve_scale_invalid`.

**Derived.** box.frozen_residual.esm, box.jacobian.esm, box.residual.esm, decay.jacobian.esm, decay.rhs.esm

## late_scale

As `state_scale` with `scale` `{"Box.z": "Box.zlate"}` and `frozen` `["Box.zlate"]`. It plans; the runtime fails the invocation (the scale is -0.5 at the state the solve sees, after the leaf), which the runtime tests check.

**Derived.** As `state_scale`.
