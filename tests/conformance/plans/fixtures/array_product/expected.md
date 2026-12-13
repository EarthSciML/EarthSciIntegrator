# array_product

**What it pins (D163, spec/plan.md §5.1.1).** A state equation over an index set written as whole-array arithmetic (name-aligned broadcast, esm-spec §4.3.4) and not lifted: `D(x) = e - kr*x - vd[2]*h*x` with `x`, `k`, `h` on `cell` (3), `vd` on `slot` (2), and `kr = k` an observed declared without a shape, which spans `cell` by esm-spec §4.3.4's union rule (as EarthSciASTDiff's band context infers it; EqWeFiC's `CBMZRateConstants.k_R001 = CBMZColumn.j_no2` is such an observed). EarthSciASTDiff differentiates an elementwise product of arrays only when it is read at a cell, so a term that reads two or more names of the state's shape (declared, or inferred for an observed declared without one) is written cell by cell, as an expanded term is under D144, whether or not `inline` expanded it; a scalar read of another array at literal subscripts (`vd[2]`) stays as it stands inside the cell form.

## named

One operator `decay` (`components: Box`), one `Rodas4` leaf.

- Terms, in order: `(Box.x, 0, 0)` = `Box.e`, a bare scalar name, kept; `(Box.x, 0, 1)` = `-(kr*x)`, which reads `kr` (inferred over `cell`) and `x`, written as `faq` over `_r1` in `cell` of `-(kr[_r1]*x[_r1])`; `(Box.x, 0, 2)` = `-(vd[2]*h*x)`, written as `faq` over `_r1` in `cell` of `-(vd[2]*h[_r1]*x[_r1])`: the read `vd[2]`, a scalar at a literal subscript of an array of another shape, is kept inside the cell form.
- The operator is pointwise, block diagonal over `Box.x`, stiff by the run config (Rodas4).
