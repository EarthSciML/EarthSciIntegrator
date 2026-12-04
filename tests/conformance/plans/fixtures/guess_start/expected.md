# guess_start: expected plan contents

spec/toy-problems.md §1.7's per-cell cubic, `z + z³ = c`, whose unknown `Cubic.z` declares no `default` and has no `ic` equation: only the guess `z0` (a parameter over `cell`, `[0.5, 1, 1.5, 2]`) starts it (D167, spec/plan.md §6.1.2). Without D167 neither planner could build a derived document of it (`E_TREEWALK_MISSING_INITIAL_VALUE`).

## newton

As `toy_cubic_roots/newton` with `warm_start` `initial`, and:

**Initial condition.** Every derived document that writes initial conditions (the residual document) writes `{"lhs": {"op": "ic", "args": ["Cubic.z"]}, "rhs": "Cubic.z0"}` in model `Cubic`, after its equations; so the planner's `u0` (spec/plan.md §4) is `z0`, `[0.5, 1, 1.5, 2]`, and the solve starts there (`warm_start` `initial`). The Jacobian document drops it (§6.2 item 4) and gives `Cubic.z` the construction value `1.0`.

**Derived.** cubic.jacobian.esm, cubic.residual.esm

## observed

As `newton` on `observed.esm`, whose guess `z0` is an observed, `z0[i] = 0.5 i` (`[0.5, 1, 1.5, 2]`), that the cubic's residual does not read. Every derived document writes the guess as `{"lhs": {"op": "ic", "args": ["Cubic.z"]}, "rhs": "Cubic.z0"}`, so `Cubic.z0` is live through that equation (spec/plan.md §6.1.1) and the residual document declares it and its definition. Before this case the Rust planner kept only the observeds a residual reaches in a residual document, and EarthSciAST could not build it (`unresolved_scoped_ref`); found on EqWeFiC's chemistry column, where MESA's residual document lacked the Kelvin guess `Ps.aw0`.

**Derived.** cubic.jacobian.esm, cubic.residual.esm
