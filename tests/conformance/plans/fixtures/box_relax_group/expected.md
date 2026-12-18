# box_relax_group: expected plan contents

`box_relax` over two index sets, for the `relax` method's `group` (D174). `Salt.E[cell, salt]` (2 × 2, lower bound 0) relaxes element by element towards `E = max(T - K, 0)` with `T = [[10, 10], [1, 5]]`, `K = [[4, 0.1], [2, 2]]` from `E0 = [[0, 0], [0.005, 0]]`; the residual couples no two elements. The observeds are `box_relax`'s, except that the measure `Salt.phi` is zero where the solid is absent and undersaturated (as MOSAIC's is).

## grouped

`relax` with `"group": ["cell"]`. **Operator `salt`.** As `box_relax`'s, over `[cell, salt]`: `structure.class` `block_diagonal`, `structure.block` one element per block; `frozen` `["Salt.L", "Salt.phi", "Salt.small", "Salt.full"]`, and `"frozen_gives_residual": true` with a `frozen_residual` document that also gives the residual (D245). **Schedule.** The `solve` node's `method.relax` holds the four maps and `group` as given, and `group_dims` `{"Salt.E": [1]}` (`cell` is the first set of `Salt.E`'s shape). **Run** (runtime tests): cell 1's salt 2 reaches 98% solid at pass 4 and stops the whole cell, salt 1 included, at `E = 8.9867`; cell 2's salt 1 snaps to 0 on the first pass and salt 2 reaches the tolerance at pass 9: `E = [8.986666666666666, 0, 9.933, 3.0116110092900468]` (column-major), 9 iterations.

## ungrouped

The same without `group`: the blocks are the operator's, one per element, so cell 1's salt 1 relaxes on to `E = 6.0232` (pass 9): `E = [6.0232220185800935, 0, 9.933, 3.0116110092900468]`, 9 iterations. The plan writes no `group_dims`.
