# toy_resolve_decay: expected plan contents

spec/toy-problems.md §1.17 (`tests/conformance/toys/resolve_decay.esm`): the algebraic operator `alg` (`Box.z`, `2 z ~ x`), the rhs operator `decay` (`x' = -z`), and one algebraic operator solved at several `solve` nodes (D201). The leaf's `dt_scope` is given as `global`: its state is a scalar, which has no cell lanes.

`operators.alg` is written once, with one residual `Box.residual[1]` paired with `Box.z`, whatever the number of its solve nodes; the derived documents are the operators' (no frozen documents: no node names a frozen observed).

## resolve

`step` `{"dt": 0.5}`; the root sequence is the solve node `z_before` (newton, `converged.residual` 1e-12, `maxiter` 50, `warm_start` `previous`), the ForwardEuler leaf `root.1` with `dt` `step`, then the solve node `z_after` (newton with `linesearch` `backtracking`, `converged.residual` 1e-10, `maxiter` 20, `warm_start` `initial`): a re-solve whose method differs from the first in its options only.

**Derived.** alg.residual.esm, alg.split_jacobian.esm, decay.rhs.esm, decay.split_jacobian.esm

## subcycle

`step` `{"dt": 0.5}`; the root sequence is the solve node `z_start`, the subcycle `substeps` (`n` 2) over the sequence of the solve node `z_sub` and the ForwardEuler leaf `root.1.subcycle.1`, then the solve node `z_end`: three solve nodes of `alg`, one inside the subcycle.

**Derived.** alg.residual.esm, alg.split_jacobian.esm, decay.rhs.esm, decay.split_jacobian.esm
