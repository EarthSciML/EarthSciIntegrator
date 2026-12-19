# box_relax_last: expected plan contents

box_relax (D173, spec/methods.md §15.9) with a state `Salt.W` (shape `cell`, no tendency, initially 0) that the relax node's `last_pass` sets (D221): after the solve, `W` is the liquid `L = T - E` at the iterate each cell's last pass started from, before that pass's snaps. MOSAIC's `mesa_ptc` leaves its water so: formed at the start of each pass, before the small salts dissolve and the salts are updated.

**Operator `salt`.** As in box_relax: kind `algebraic`, locality `pointwise`, `block_diagonal`, `bounds` `{"Salt.E": {"lb": 0}}`, `frozen` `["Salt.L", "Salt.phi", "Salt.small", "Salt.full"]`: the relax observeds in the order capacity, measure, snap, stop, then the `last_pass` observeds (spec/plan.md §6.5), here `Salt.L` again, listed once. As in box_relax, the `frozen_residual` document also gives the residual and the entry has `"frozen_gives_residual": true` (D245). `W` has a zero right-hand side, so it is in no operator.

## last

box_relax's `relax` with `"last_pass": {"Salt.W": "Salt.L"}`, written as given in the solve node's `relax`. At run time the solids are box_relax's, `E = (6.02322..., 0, 9.933)` with 9 iterations, and `W = (3.97678..., 0.995, 0.067)`: cell 2 snaps on its first pass, so its liquid is the one before the snap (1 - 0.005), not 1; cells 1 and 3 stop at the iterate they keep. The tape's solve record carries `last_pass` with these values.

## last_accept

As `last` with `maxiter` 3 and `on_maxiter` `"accept"`: the solids are box_relax's `relax_accept`, `E = (8.98667, 0, 9.933)`, and `W = (0.8, 0.995, 0.67)`: cells 1 and 3 still take passes at the cap, so their liquid is the one after two passes, one step behind the solids kept.

**Derived.** salt.frozen_residual.esm, salt.jacobian.esm, salt.residual.esm in both cases.
