# picard_pairing: expected plan contents (D134)

The model: unknowns `P.x`, `P.y` over `cell` (2), the observed `P.nu = 1 + x^2 + y^2`, and two array equations,
`0 = c - nu x` (x's) then `0 = d - nu y` (y's). Read through `nu` each residual reads both unknowns on the diagonal.

- `picard` (`freeze: ["P.nu"]`): the diagonal pairs come from the probe with `nu` held (spec/plan.md §5.9.4), so
  residual 1 reads only `x` and residual 2 only `y`: `residuals` pair `P.residual[1]` with `P.x` and
  `P.residual[2]` with `P.y`. The plan also has the frozen documents (§6.5).
- `newton`: the full structure; Kuhn's augmenting paths (§5.9.5) pair residual 1 with `x`, then residual 2 takes
  `x` and residual 1 moves to `y`: `P.residual[1]` with `P.y`, `P.residual[2]` with `P.x`. Allowed: the node is
  unbounded and not ptc, so the ambiguity is not refused (§5.9.6).
