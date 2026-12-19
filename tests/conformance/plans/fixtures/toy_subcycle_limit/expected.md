# toy_subcycle_limit: expected plan contents

spec/toy-problems.md §1.14 (`tests/conformance/toys/subcycle_limit.esm`): the algebraic operator `alg` (`Box.z` over `cell`, `z + z^3 ~ c`), the rhs operator `decay` (`x' = -z x`), and an adaptive `subcycle` over the solve and the decay leaf sized by an expression limit (spec/run-config.md §3.4, §4.8; spec/plan.md §6.8; D182). The leaf's `dt_scope` is given as `global`.

## after

The root is the subcycle, `limits` `[{"expr": {"args": [0.1, "Box.k"], "op": "/"}, "name": "zlim"}, {"max": 1}]` as written, `resolution` 0.01, `after` `z_solve`; its child the sequence of the solve node `z_solve` (newton, `block_lu`) and the ForwardEuler leaf with `dt` `step`. `step` `{"dt": 1, "hit": []}`.

**Derived.** alg.jacobian.esm, alg.residual.esm, decay.rhs.esm, decay.split_jacobian.esm, zlim.limit.esm. `zlim.limit.esm`'s `FrozenEval.frozen_1` is scalar, `D(frozen_1)` the `faq` over `_l1` from `cell` with `reduce` `"min"` of `0.1 / index(Box.k, _l1)`, and it keeps the observed `Box.k`.

## before

As `after` without the subcycle's `after`.

## scalar

As `after` with the limit `zlim_scalar`, `0.1` over a `faq` with no output indices and `reduce` `"max"` of `index(Box.k, i)`: a scalar expression, so `D(frozen_1)` is the expression as written. **Derived.** as `after`, with `zlim_scalar.limit.esm` for `zlim.limit.esm`.

## after_map

As `after` with the map operator `seed` (`{"map": {"Box.x": "Box.k"}}`, no `bind_dt`) and its map node `seed` between `z_solve` and the leaf, the subcycle's `after` `seed` (a map node among the leading nodes, D196), `limits` `[{"expr": {"args": [0.1, "Box.x"], "op": "/"}, "name": "xlim"}, {"max": 1}]`, `resolution` `"none"`. **Derived.** as `after`, with `xlim.limit.esm` for `zlim.limit.esm` (`D(frozen_1)` the `faq` over `_l1` from `cell` with `reduce` `"min"` of `0.1 / index(Box.x, _l1)`) and `seed.map.esm` for the map.
