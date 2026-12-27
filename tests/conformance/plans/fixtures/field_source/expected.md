# field_source: expected plan contents

The model (`model.esm`): one state `Box.u[cell]` (4 cells), scalar parameters `Box.k`, `Box.e`, and the array parameter `Box.s[cell]`, the gridded field of M4's emission-scale stage; one operator `source` = `{"components": "Box"}`, pointwise, linear in u, not depending on t.

## auto

The case runs one `Tsit5` leaf over [0, 2] with an adjoint with respect to `u0`, `params:numeric` and `fields:Box.s`.

- **Derived documents**: `source.rhs.esm`, `source.jacobian.esm` and, since `wrt` names parameters, `source.vjp.esm` (spec/plan.md §6.6): model `VjpEval`, input `_lam_Box_u` over `[cell]`, outputs `_vjp_Box_e`, `_vjp_Box_k` and `_vjp_Box_s`, the last over `[cell]` (the field's cotangent, one element per cell).
- **State product**: the leaf is explicit, so the plan also has `source.vjp_u.esm` (§6.6) and the entry `vjp_u`, `lam` as `vjp`'s, output `Box.u`.
- **Operator entry** `vjp`: `lam` `{"Box.u": "_lam_Box_u"}`, `vjp` `{"Box.e": "_vjp_Box_e", "Box.k": "_vjp_Box_k", "Box.s": "_vjp_Box_s"}`.
- **`checkpoint_schedule`** `{"kind": "all", "macro_steps": 0}`.

The exact solution: with $c_i = 1 + (i-1)/4$, $u_i(T) = u_{0,i} e^{-kT} + (e s_i c_i/k)(1 - e^{-kT})$, so $\partial J/\partial s_i = e c_i (1 - e^{-kT})/k$ for $J = \sum_i u_i(T)$, $T = 2$; the discrete gradient agrees with it to the method's accuracy.
