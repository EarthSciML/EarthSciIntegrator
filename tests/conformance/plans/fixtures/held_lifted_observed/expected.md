# held_lifted_observed: expected plan contents (D165, D187)

Model: index sets `x` (3) and `y` (2). `Host` holds the particles `a[x, y]` (defaults `[[1.0, 0.5], [2.0, 1.5], [0.25, 3.0]]`) and the gas `g[x]` (`[3.0, 1.0, 2.0]`), with the observed `gb[x, y] = g[x]`, `D(a) = rate - loss` and `D(g[i]) = -Σ_j (rate[i, j] - loss[i, j])`. `Mtc`, a 0-D component, computes the mass-transfer coefficient `kg = c0 (1 + a)` (`c0 = 0.5`) from `Host.a`, and has a state `age` (1.0) with `D(age) = -c0 age`. `Rates`, another 0-D component, computes `rate = gas kg` and `loss = kg a` from `Host.gb`, `Mtc.kg` and `Host.a`. `Host.rate` and `Host.loss` come from `Rates`. Every coupling is a pointwise `param_to_var` `variable_map`, so `Mtc.kg`, `Rates.rate` and `Rates.loss` are observeds declared without a `shape` whose definitions span `[x, y]` (esm-spec §4.3.4; `undeclared_axes`, D163). Operators `transfer` (components `Host`, `Rates`) and `mtc` (component `Mtc`); step 1 over the model's [0, 2].

## split

`sequence[leaf transfer BackwardEuler dt "step" implicit_solve linearized dense_lu, leaf mtc ForwardEuler dt "step"]`. The transfer leaf does not advance `mtc`, which owns `Mtc.kg`, so transfer's plan entry has `"held": ["Mtc.kg"]` and the plan has `derived/transfer.held.esm`.

- **The held state is an array (D187).** `derived/transfer.rhs.esm` declares `Mtc.kg` as `{"type": "unknown", "default": 0.0, "shape": ["x", "y"]}`. Its equation is `D(Mtc.kg)` equal to the `makearray` of `0.0` over `[[1, 3], [1, 2]]`, in place of its definition. Before D187 it was a scalar, `D(Mtc.kg) = 0.0`, and the planner failed.
- **The held-values document.** `transfer.held.esm` declares `FrozenEval.frozen_1` with shape `["x", "y"]`, and its equation reads `Mtc.kg` cell by cell: a `faq` over `_r1` from `x` and `_r2` from `y` of `index(Mtc.kg, _r1, _r2)`.
- **No band into the held observed.** transfer's bands are the four couplings `(Host.a, Host.a)`, `(Host.a, Host.g)`, `(Host.g, Host.a)` (contracted over `y`) and `(Host.g, Host.g)`. None has column `Mtc.kg`.
- **Run.** Given the held `K = c0 (1 + a)` at the step's start, the step is linear, so the linearized step is backward Euler. In each cell `i`, with `w_j = Δ K_ij / (1 + Δ K_ij)`:
  - `g_i ← (g_i + Σ_j w_j a_ij) / (1 + Σ_j w_j)`;
  - `a_ij ← (1 - w_j) a_ij + w_j g_i`, using the new `g_i`;
  - then `age ← age (1 - Δ c0)`.

  Both runtimes' `held_runtime` tests check this.
