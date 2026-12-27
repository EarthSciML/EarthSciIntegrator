# initial_state: expected plan contents

Start values that no operator's document gives (spec/plan.md §6.16). Each model has one component `Store` on `x` (3 cells) whose states decay, `D(x) = -k x`, one operator `decay` = `{"components": "Store"}`, and one fixed `Tsit5` leaf. The data are `tests/conformance/toys/data/data_decay/scale.nc`, `S` = (1, 1.25, 1.5), through the static source `Scale`. Every plan has `derived/initial-state.esm` (kind `initial_state`, no operator), and `decay.rhs.esm` and `decay.jacobian.esm` are as for any pointwise operator: they declare the data-fed parameters as ordinary ones with their `default`s, since no term reads them (§6.3).

## data

`model.esm`: `ic(u) = s`, `ic(v) = twice` with the observed `twice = 2 s`, and `ic(w) = start`, where `start` is mapped by `param_to_var` from `File.s`. `initial-state.esm` declares `Store.s` and `File.s` with their `data` rule and has the stub of `Scale`, the three `ic` equations and the observed `Store.twice`. `forcing` has both parameters, and no operator has a `forcing` entry.

A run starts from u = (1, 1.25, 1.5), v = (2, 2.5, 3) and w = (1, 1.25, 1.5). From the first operator's document it would start from (1, 1, 1), (2, 2, 2) and (1, 1, 1).

## system

`system.esm`: `ic(u) = s` and `ic(z) = ic(u) + 1`, an initialization system (esm-spec §11.4.3). `initial-state.esm` has both, the second after the `ic` equation of `u`.

A run starts from u = (1, 1.25, 1.5) and z = (2, 2.25, 2.5), not from z's `default` 9.

## system_no_data

`system_no_data.esm`: the same with `s` an ordinary parameter, 2. The plan has no `forcing`, and `initial-state.esm` no `data_sources`.

A run starts from u = (2, 2, 2) and z = (3, 3, 3).

## system_only

Only the initialization equation `ic(z) = ic(u) + s` reads `s`. Its data rule
must survive in the initial-state document. With `ic(u) = 2`, z starts at
(3, 3.25, 3.5). Using the default 7 would give (9, 9, 9).

## indexed

`indexed.esm` exercises dependency discovery on the flattened model. For
`ic(u) = start`, only the definition of cell 1 reads `s`. The definition
of cells 2–3 must leave that dependency intact.

It exercises the search only and has no plan. Both planners refuse a model
whose data is read through an array defined by several equations: "Scoped
reference 'Store.s' cannot be resolved".
