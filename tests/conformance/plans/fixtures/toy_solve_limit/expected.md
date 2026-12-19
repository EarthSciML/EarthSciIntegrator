# toy_solve_limit: expected plan contents

spec/toy-problems.md §1.13 (`tests/conformance/toys/solve_limit.esm`): the algebraic operator `alg` (`Box.z`, `z + z^3 ~ c`), the rhs operator `decay` (`x' = -z x`), and the limit document of `Box.lim` (spec/plan.md §6.8). The leaf's `dt_scope` is given as `global`: its state is a scalar, which has no cell lanes.

## after

`step` `{"after": "z_solve", "hit": [], "limits": ["Box.lim", {"max": 1}], "resolution": 0.01}` (D138); the root sequence is the solve node `z_solve` (newton, `block_lu`), then the ForwardEuler leaf `root.1` with `dt` `step`.

**Derived.** Box.lim.limit.esm, alg.jacobian.esm, alg.residual.esm, decay.rhs.esm, decay.split_jacobian.esm

## before

As `after` without `step.after`.
