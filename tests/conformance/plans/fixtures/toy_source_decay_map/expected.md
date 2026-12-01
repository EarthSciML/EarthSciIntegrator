# toy_source_decay_map: expected plan contents

The model (spec/toy-problems.md §1.6, `tests/conformance/toys/source_decay_map.esm`): one scalar state `Box.u`,
`D(u) = a`; the observed `Box.u_decayed = u exp(-r dt)`, the map written eqice's way, reading the parameter `Box.dt`;
the observed `Box.dtcap = cfl / (1 + u)`, a step limit. `a` = 1, `r` = 0.5, `cfl` = 0.5; `solver.time_span` 0–4.

**Operators.** `source` (`select` component `Box`): the one term of `D(u)`, pointwise. `decay`, a map operator
(spec/plan.md §5.1.5, D132): `{"kind": "map", "map": {"Box.u": "Box.u_decayed"}, "writes": ["Box.u"],
"bind_dt": {"Box.dt": "node"}}`; no terms, locality or structure.

**Derived documents.** `source.rhs.esm`, `source.jacobian.esm`, and `decay.map.esm` (§6.8): §6.5's frozen residual
form, every state's right-hand side zero, `FrozenEval.frozen_1` with `D(frozen_1) = Box.u_decayed` and the live
observed's definition. With an observed limit, also `Box.dtcap.limit.esm`, the same with `D(frozen_1) = Box.dtcap`.

## map

`step.dt` 0.5; `sequence[leaf source (ForwardEuler, dt step), map decay]`. The map node is written
`{"bind_dt": {"Box.dt": "node"}, "id": "root.1", "map": "decay"}`.

## limits

The same schedule as `map`; `step` `{"limits": ["Box.dtcap", {"max": 0.3}], "resolution": 0.01, "hit": []}`.

## subcycle

`step.dt` 1; the source leaf under `subcycle` with `limits: ["Box.dtcap"]`, then the map.

## subcycle_own_resolution

As `subcycle`, with `step.resolution` 0.1 s and the subcycle's own `resolution` (D142) 0.05 s, written in seconds
on the resolved subcycle node. `step` carries `resolution` 0.1.

## subcycle_no_resolution

As `subcycle_own_resolution`, with the subcycle's own `resolution` `"none"`, written as given.
