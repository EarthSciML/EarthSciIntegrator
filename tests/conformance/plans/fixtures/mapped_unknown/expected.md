# mapped_unknown: expected plan contents (D200)

Model `Box` over `cell` (3): state `x` (1.0), algebraic unknowns `z` and `w` (0.0), parameter `c` [0.5, 1, 2], observed `z_map = (c + x)/2`; equations `2 z − (c + x) = 0` (`Box.residual[1]`), `w + w³ − z = 0` (`Box.residual[2]`), `D(x) = −w x`. Operators `alg_z` (terms `Box.residual[1]`), `alg_w` (terms `Box.residual[2]`) and `decay` (locality pointwise); `step.dt` 0.25 over [0, 1]. At runtime both cases give z = (c + x)/2, w the root of w + w³ = z, then x ← x − 0.25 w x, per macro step (rust tests/mapped_unknown_runtime.rs, julia test/mapped_unknown_runtime.jl).

## solved

`sequence[solve z_solve (alg_z, Box.z, newton), solve w_solve (alg_w, Box.w, newton), leaf decay ForwardEuler dt "step"]`. Both algebraic operators have plan entries of kind `algebraic`, each residual paired with its own unknown, and residual and Jacobian documents.

**Derived.** alg_w.residual.esm, alg_w.split_jacobian.esm, alg_z.residual.esm, alg_z.split_jacobian.esm, decay.rhs.esm, decay.split_jacobian.esm

## mapped

`alg_z` has `"mapped": ["Box.z"]` and the map operator `z_pass` writes `Box.z` from `Box.z_map`: `sequence[map z_map (z_pass), solve w_solve, leaf decay]`. No node solves `alg_z`; its plan entry is `{"kind": "mapped", "mapped": ["Box.z"], "residuals": [{"id": "Box.residual[1]", "origin": "Box"}]}`, with no derived documents and no validation entry. `z_pass`'s entry is `{"kind": "map", "map": {"Box.z": "Box.z_map"}, "writes": ["Box.z"]}`, with its map document.

**Derived.** alg_w.residual.esm, alg_w.split_jacobian.esm, decay.rhs.esm, decay.split_jacobian.esm, z_pass.map.esm
