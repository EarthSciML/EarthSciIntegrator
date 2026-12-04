# cell_block_wide: expected plan contents

D179: `cell_block_leaf`'s condensation, a gas `Cond.g01` over `lev` (3) onto particle masses `Cond.r` over `lev` × `bin` (3 × 2), with `g01` converted along a chain of 15 more gases `Cond.g02` … `Cond.g16` over `lev` at rate `c` = 20. `axes` names `lev` the vertical axis and no horizontal one, so `bin` lies inside a cell (D123).

**Operator `cond`.** kind `rhs`; locality `pointwise`; `writes` the 16 gases and `Cond.r`; structure class `cell_block` (the gas's tendency sums over bins), with `block` `cell_axes` `["lev"]`, 17 `vars` and 18 elements per block (the 16 gases and `Cond.r` at bins 1 and 2). The leaf's states have mixed shapes, so its Jacobian storage is `cell_block`: one 18 × 18 block per level (spec/operator-interface.md §4, §8.3).

## rodas4

The leaf `cond`, `Rodas4`, `linsolve` omitted: the leaf's storage is `cell_block`, so it resolves by the pointwise row of §5.5.3 to `{"block_lu": {"pivot": true, "refine": 0}}` although the block has 17 variables, more than the 16 above which a `block_diagonal` leaf takes `sparse_block_lu`; `control` `reltol` 1e-6, `abstol` 1e-9, `controller` `PI`, `dt_scope` `global` (a `cell_block` leaf has no lanes).

## rodas4_dense

As `rodas4`, `linsolve` `{"dense_lu": {}}`.

**Derived.** cond.jacobian.esm, cond.rhs.esm in every case; the operator does not depend on `t`, so no time-derivative document.
