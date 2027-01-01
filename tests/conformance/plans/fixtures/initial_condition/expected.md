# initial_condition: expected plan contents

The model (`model.esm`): `data_decay_ic` (spec/toy-problems.md §4.4) with a scalar parameter `Decay.c`, an array parameter `Decay.g[x]`, and the initial condition `ic(u[i]) = c s[i] + g[i] + 1e4 F_k[1, i]`: it reads the scalar parameter, the field, the `const` data-fed parameter `Decay.s` and the record of the two-record hourly rate `Decay.F_k` in effect at the run's start, which the first epoch's steps also read. One operator `decay` = `{"components": "Decay"}`; the run is [81000, 91800] s (`solver.time_span`).

The run's initial state is that of `derived/initial-state.esm` (kind `initial_state`, spec/plan.md §6.16), which both cases have: the `ic` equation of `u` with `Decay.s` and `Decay.F_k` declared as data.

## auto

One `Tsit5` leaf, an adjoint with respect to `u0`, `params:Decay.c`, `fields:Decay.g` and `forcing:Decay.*`.

- **Operator products** as for any adjoint plan: `decay.vjp.esm` on the parameters axis (`Decay.c`, `Decay.g`; the right-hand side reads neither, so their outputs are zero) and `decay.vjp_forcing.esm` on the forcing axis (`Decay.F_k`, `Decay.s`). Its leaf is explicit, so it also has the state product `decay.vjp_u.esm` (§6.6), in both cases.
- **The initial condition** (spec/plan.md §6.15, D287): since the `ic` equation reads `Decay.c`, `Decay.g`, `Decay.F_k` and `Decay.s`, the plan has `derived/initial-condition.rhs.esm` (kind `initial`: `decay.rhs.esm` with `D(Decay.u)` set to the `ic` expression and no `ic` equation), `derived/initial-condition.vjp.esm` (kind `initial_vjp`, outputs for `Decay.c` and `Decay.g`) and `derived/initial-condition.vjp_forcing.esm` (kind `initial_vjp_forcing`, outputs for `Decay.F_k` and `Decay.s`), none with an operator, and `initial_condition` with `vjp` and `vjp_forcing`, each `lam` `{"Decay.u": …}`.

## fields_only

The same run with an adjoint with respect to `u0` and `fields:Decay.g` alone: `initial_condition` has `vjp` only (output `Decay.g`), and there is no `initial-condition.vjp_forcing.esm` and no operator `vjp_forcing`.
