# toy_freeze_relax: expected plan contents

spec/toy-problems.md §1.15 (`tests/conformance/toys/freeze_relax.esm`): the rhs operator `relax` (`Box.a`, `Box.g`) reading the observed `Box.heff = H0 (1 + c a)`; a `BackwardEuler` leaf with `implicit_solve` `linearized` and `dt` `step` (D166), `step.dt` 1 on [0, 2].

## frozen

The leaf's `freeze` is `["Box.heff"]` (D189): the operator `relax` holds `Box.heff` (`held` `["Box.heff"]`, D165) although it owns it, so its right-hand-side and Jacobian documents carry it as a held state and the Jacobian has no derivative through it; `derived/relax.held.esm` evaluates it. The resolved leaf keeps its `freeze` (spec/plan.md §7.1, D210).

## unfrozen

As `frozen` without `freeze`: `relax` holds nothing.
