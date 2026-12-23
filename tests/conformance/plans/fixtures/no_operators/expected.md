# no_operators: expected plan contents

A model with no operator (D226): `M.x` (`default` 2.0) and `M.y` (no `default`, `ic(M.y) = 2 M.k`, so 3.0) have `D(x) = 0` and `D(y) = 0`, so no term; `M.k` = 1.5 is a parameter and `M.z = k x y` an observed. `solver.time_span` is 0–1.

## auto

`schedule: "auto"`, `step.dt` 0.25.

**Terms and operators.** None: `operators` is `{}`.

**Schedule.** No locality class has an operator, so `"auto"` is the empty sequence (spec/run-config.md §4.1, spec/plan.md §5.5.5): `{"id": "root", "sequence": []}`.

**Other keys.** `step` `{"dt": 0.25, "hit": []}`; `time` `{"start": 0, "end": 1}`; `partition` `{"ranks": [1, 1], "shards": {}, "tiles": [1, 1]}` (no leaf); `precision` `{}` (no leaf); `validation` the `rhs_sum` entry alone, passed (no operator, so no `non_empty` entry).

**Derived documents.** `state.esm` alone, kind `state`, no `operator` (spec/plan.md §6.11): §6.1's document of no terms named `state`, declaring `M.x`, `M.y` and `M.k`, the equations `D(M.x) = 0.0` and `D(M.y) = 0.0` and `ic(M.y) = 2 * M.k`. `M.z` is not live (no `ic` equation reads it), so it is not declared. Run, the state stays (2.0, 3.0) at every output.

## empty

The empty sequence written out, `{"sequence": []}`, with an `adjoint` (`sum` of `M.x` at `final`, `wrt` `u0` and `params:numeric`).

The plan is `auto`'s, with `checkpoint_schedule` `{"kind": "all", "macro_steps": 0}` and its own `inputs.run_config`, and, since `ic(M.y) = 2 * M.k` reads `M.k`, which `params:numeric` matches, the initial-condition documents (spec/plan.md §6.15, D287): `initial-condition.rhs.esm` (kind `initial`, built from the document of no terms: `D(M.x) = 0` with no `ic`, `D(M.y) = 2 * M.k`) and `initial-condition.vjp.esm` (kind `initial_vjp`, output `M.k`), and `initial_condition` `{"vjp": {"lam": {"M.x": "_lam_M_x", "M.y": "_lam_M_y"}, "vjp": {"M.k": "_vjp_M_k"}}}`. The gradient of $J = x(t_f) = 2$ is 1 for `M.x`, 0 for `M.y` and 0 for every parameter: `M.k` reaches $J$ only through $y(t_0)$, whose cotangent is 0.
