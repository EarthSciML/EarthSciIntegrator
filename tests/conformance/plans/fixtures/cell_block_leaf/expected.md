# cell_block_leaf: expected plan contents

D179: a gas `Cond.g` over `lev` (3) condenses onto particle masses `Cond.r` over `lev` × `bin` (3 × 2) at rates `k` = (5, 50) toward `r = K g`, `K` = (1, 2), with a source `s` per level. `axes` names `lev` the vertical axis and no horizontal one, so `bin` lies inside a cell (D123).

**Operator `cond`.** kind `rhs`; locality `pointwise`; `writes` ['Cond.g', 'Cond.r']; structure class `cell_block` (the gas's tendency sums over bins, so its band's column has another rank than its row, EarthSciASTDiff#86), with `block` `cell_axes` `["lev"]` and three elements per block, `Cond.r` at bin 1, `Cond.g` and `Cond.r` at bin 2 in elimination order, the gas coupled to each mass and each mass to the gas (`pattern` and `lu_pattern` `[[1,1],[1,2],[2,1],[2,2],[2,3],[3,2],[3,3]]`). The leaf's states have mixed shapes, so its Jacobian storage is `cell_block`: one 3 × 3 block per level (spec/operator-interface.md §4, §8.3).

## linearized

The leaf `cond`, `BackwardEuler`, `dt` `step` (1 s), `implicit_solve` `linearized` (D166), `jacobian` `symbolic`, `linsolve` `{"block_lu": {"pivot": true, "refine": 0}}` as given, `control.dt_scope` `global`.

## linearized_dense

As `linearized`, `linsolve` `{"dense_lu": {}}`.

## rodas4

The leaf `cond`, `Rodas4`, `linsolve` omitted: the leaf's storage is `cell_block`, so it resolves by the pointwise row of §5.5.3 to `{"block_lu": {"pivot": true, "refine": 0}}` (two block variables); `control` `reltol` 1e-6, `abstol` 1e-9, `controller` `PI`, `dt_scope` `global` (a `cell_block` leaf has no lanes).

## rodas4_dense

As `rodas4`, `linsolve` `{"dense_lu": {}}`.

## trbdf2_nopivot

The leaf `cond`, `TRBDF2`, `linsolve` `{"block_lu": {"pivot": false, "refine": 0}}`, `control` as `rodas4`'s.

## trbdf2_dense

As `trbdf2_nopivot`, `linsolve` `{"dense_lu": {}}`.

**Derived.** cond.jacobian.esm, cond.rhs.esm in every case; the operator does not depend on `t`, so no time-derivative document.
