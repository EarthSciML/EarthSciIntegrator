# bounded_own_columns: expected plan contents (D254)

`box_scaled`'s bounded box (spec/toy-problems.md §1.8), whose residual reads the state `Src.s` of another operator: `Σ_j w_ij z_j − b_i · Src.s = 0` with `w_ii = 2`, `w_ij = 1` otherwise, `z` bounded by `0 ≤ z ≤ zcap = 1.5 zmax`. `Src` has the state `s` (1.0) with `D(s) = −0.5 s`.

## split

Operators `box` (components Box) and `src` (components Src); `sequence[leaf src ForwardEuler dt "step", solve box over Box.z]`. Every use of `box` that reads its Jacobian is the solve of its own unknowns, so the plan writes `box.split_jacobian.esm` with only the bands whose column is `Box.z` (spec/plan.md §6.2, D254), and the planner's check of the bounds' sign (§5.9.7) evaluates that document, whose fields are those bands. `structure.bands` stays the full list, with the band in `Src.s`.

**Derived.** box.frozen_residual.esm, box.residual.esm, box.split_jacobian.esm, kept.esm, src.jacobian.esm, src.rhs.esm
