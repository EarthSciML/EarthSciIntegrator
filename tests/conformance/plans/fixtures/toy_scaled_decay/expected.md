# toy_scaled_decay: expected plan contents

spec/toy-problems.md §1.23 (`tests/conformance/toys/scaled_decay.esm`): the pointwise operators `plain` (`Box.y`) and `scaled` (`Box.x`), both over (`kind`, `lev`), and the observed `Box.tol = a/m` over `lev`, which no operator reads. Each case is a sequence of two nodes, one for each operator, the second naming `Box.tol` as its absolute tolerance (spec/run-config.md §4.2). `step` `{"dt": 0.5}`.

In every case `derived` holds, beside the documents the operators have without the name, `derived/Box.tol.abstol.esm`, kind `abstol`, operator `Box.tol` (spec/plan.md §6.8): `FrozenEval.frozen_1` of shape `["lev"]` and `default` 0.0, `D(frozen_1)` the `faq` with `output_idx` `["_r1"]`, `_r1` over `lev`, of `Box.tol` at `_r1`. The first node's resolved settings hold no `abstol_dims`.

## leaf

The second leaf's `control` has `abstol` `"Box.tol"` and `abstol_dims` `{"Box.x": [2]}`: `lev`, the value's only index set, is the second dimension of `Box.x`. `dt_scope` `global`.

## leaf_cell

As `leaf` with `dt_scope` `cell` and `abstol` `{"Box.x": "Box.tol"}` as given; `abstol_dims` is the same.

## group_limits

Two subcycles with `group` `["lev"]` and `limits` `[{"max": 0.25}]`; the second's leaf has `control.abstol` `"Box.tol"` with `abstol_dims` `{"Box.x": [2]}`. The coupling test passes: `Box.tol` reads no state.

## group_tolerance

Two subcycles with `group` `["lev"]` and `tolerance`; the second's has `abstol` `{"Box.x": "Box.tol"}` and `abstol_dims` `{"Box.x": [2]}`. Its leaf's `control` has the default `abstol` and no `abstol_dims`.
