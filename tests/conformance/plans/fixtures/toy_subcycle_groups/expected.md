# toy_subcycle_groups: expected plan contents

spec/toy-problems.md §1.16 (`tests/conformance/toys/subcycle_groups.esm`): the algebraic operator `alg` (`Box.z` over `cell`, `z + z^3 ~ c`), the rhs operators `decay` (`x' = -k x`, `k = s z`), `mix` (`w' = m (x_1 - w)`) and `vdecay` (`v' = -0.1 x1 v`, `x1 = x_1`), and a subcycle with `group` or `tolerance` (spec/run-config.md §4.8; spec/plan.md §6.8, §7.1; D196) over the solve and the decay leaf, followed by the ForwardEuler leaf over `mix` and `vdecay`, which read the first cell's `x` and so stay outside the subcycle. Every leaf's `dt_scope` is given as `global`. `step` `{"dt": 1, "hit": []}`.

## limits

The root is a sequence. Its first child is the subcycle `groups`: `group` `["cell"]`, `group_dims` `{"Box.x": [1], "Box.z": [1]}` (the variables its child writes: the decay leaf's state and the solve's unknown), `limits` `[{"expr": {"args": [0.1, "Box.k"], "op": "/"}, "name": "xlim"}]` as written, `after` `z_solve`, `resolution` `"none"`, no `tolerance`; its child the sequence of the solve node `z_solve` (newton, `block_lu`) and the ForwardEuler leaf over `decay` with `dt` `step`. The second child is the ForwardEuler leaf over `mix` and `vdecay`. The coupling test passes: the decay terms read `x` and `z` at their own cell, the solve's residual reads `z` at its own cell, and the limit reads `k` at its own cell.

**Derived.** alg.jacobian.esm, alg.residual.esm, decay.rhs.esm, decay.split_jacobian.esm, mix.jacobian.esm, mix.rhs.esm, vdecay.jacobian.esm, vdecay.rhs.esm, xlim.limit.esm. `xlim.limit.esm`'s `FrozenEval.frozen_1` has `shape` `["cell"]` (the group sets) and `default` 0.0; `D(frozen_1)` is the `faq` with `output_idx` `["_l1"]`, `ranges` `_l1` from `cell` and `reduce` `"min"` of `0.1 / index(Box.k, _l1)`: the limit's value at each cell. **Handed (spec/plan.md §6.14).** The limit is evaluated at the entry of `decay`'s leaf (child 1, the child after `after`) and the leaf, a one-step ForwardEuler leaf under the subcycle, only at its entry state; both read the observed `Box.k = s·z`, which reads only `z`, written by `z_solve` (child 0). So `handed` is `[{"node": "root.0.subcycle", "from": 1, "to": 1, "document": "derived/root.0.subcycle.1.handed.esm", "observeds": ["Box.k"], "readers": {"derived/decay.rhs.esm": {"Box.k": "Box.k"}, "derived/xlim.limit.esm": {"Box.k": "Box.k"}}}]`, the handed document a map document of `[Box.k]` with no operator, and in `decay.rhs.esm` and `xlim.limit.esm` `Box.k` is a state (`default` 0.0, shape `["cell"]`) with `D(Box.k)` 0 in place of its definition. `decay.jacobian.esm` is built from the full right-hand side and keeps `k`'s definition.

## faq

As `limits` with the limit `xlim_faq`, a `faq` with output indices at the top: `output_idx` `["i"]`, `ranges` `i` from `cell`, `reduce` `"min"`, `expr` `0.1 / index(Box.k, i)`, as written. **Derived.** as `limits`, with `xlim_faq.limit.esm` for `xlim.limit.esm` (also in `handed`): `frozen_1` of `shape` `["cell"]`, `D(frozen_1)` the `faq` with `output_idx` `["i"]`, `ranges` `i` from `cell` and `reduce` `"min"` whose `expr` is the written `faq`'s `expr`, `0.1 / index(Box.k, i)`: no range of the written `faq` remains once its output symbol is removed.

## tolerance

As `limits` with `tolerance` `{"abstol": 1e-09, "reltol": 0.001}` on the subcycle, as written; no `handed` (a sequence under a subcycle with `tolerance` has no spans, §6.14).

## tolerance_whole

The subcycle has `tolerance` `{"reltol": 0.0001}` and neither `group` nor `limits`: the resolved subcycle is `{"id": "groups", "subcycle": …, "tolerance": {"abstol": 0.000001, "reltol": 0.0001}}` (the default `abstol`), with no `group_dims`, `limits`, `after` or `resolution`. **Derived.** as `limits` without a limit document; no `handed` (a sequence under a subcycle with `tolerance` has no spans).
