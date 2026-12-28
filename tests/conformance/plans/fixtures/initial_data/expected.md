# initial_data: expected plan contents

The model (`model.esm`): a state `Store.u[x]` (3 cells, `default` 1) with `D(Store.u) = 0`, so no term and no operator (D226), and the initial condition `ic(u[i]) = c s[i] g[i]`, which reads the scalar parameter `Store.c` (2), the field `Store.g[x]` (0.5) and the data-fed parameter `Store.s[x]` (`default` 1), fed by the static source `Scale` (`tests/conformance/toys/data/data_decay/scale.nc`, values 1, 1.25 and 1.5). Only the `ic` equation reads `Store.s`. The run is 0–3600 s (`solver.time_span`); every case has the empty sequence written out and an adjoint of the `sum` of `Store.u` at `final`.

All cases: `operators` `{}`; `schedule` `{"id": "root", "sequence": []}`; `step` `{"dt": 3600, "hit": []}`; `forcing` `{"Store.s": {"cadence": "const", "file_variable": "S", "records_per_sample": 1, "shape": ["x"], "source": "Scale"}}` (the `ic` equation makes `Store.s` used, spec/plan.md §4.1); `derived/state.esm` (kind `state`), `derived/initial-state.esm` (kind `initial_state`, spec/plan.md §6.16: the state document with `Store.s` declared as data, from which a run starts) and the initial-condition documents (spec/plan.md §6.15, D287): `initial-condition.rhs.esm` (kind `initial`, declaring `Store.s` as data) and the products below.

Runs (spec/adjoint.md §6.2, D291): the initial state is $c\,s\,g$ = (1, 1.25, 1.5) with the provider's $s$, and $J = 3.75$; $\partial J/\partial c = \sum s\,g = 1.875$, $\partial J/\partial g_i = c\,s_i$ = (2, 2.5, 3) and $\partial J/\partial s_i = c\,g_i = 1$, each with the provider's $s$ whichever of them `wrt` names (with the declared default $s = 1$ they would be 1.5 and (2, 2, 2)).

## all

`wrt` `u0`, `params:Store.c`, `fields:Store.g` and `forcing:Store.s`: `initial_condition` has `vjp` (outputs `Store.c` and `Store.g`, document `initial-condition.vjp.esm`, kind `initial_vjp`) and `vjp_forcing` (output `Store.s` over its whole buffer, box `{"offset": [0], "shape": [3]}`, document `initial-condition.vjp_forcing.esm`, kind `initial_vjp_forcing`). A runtime finds the data layer through the initial condition, since no operator reads data.

## params_only

`wrt` `u0` and `params:Store.c`: `initial_condition` has `vjp` alone (output `Store.c`), and no `vjp_forcing`. The runtime still reads `Store.s` from its provider for the parameter product.

## fields_only

`wrt` `fields:Store.g` alone: `initial_condition` has `vjp` alone (output `Store.g`).
