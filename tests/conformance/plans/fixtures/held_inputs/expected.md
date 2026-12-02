# held_inputs: expected plan contents (D165)

Model: `Asm` holds scalar states `T` (290) and `q` (0.01), with `D(T) = rad_heat + pbl_heat` and `D(q) = pbl_moist`, the processes' tendencies reaching it through `variable_map` couplings. `Rad` computes `heat = -k (T - 250) T / 290`; `Pbl` computes `heat = c (295 - T) + f Rad.heat` (it reads radiation's heating, as WRF's boundary layer reads `rthraten`) and `moist = c (0.015 - q)`. `inline: ["Asm"]`, so the terms are `Asm.T`: `Rad.heat` (owner Rad), `Pbl.heat` (owner Pbl); `Asm.q`: `Pbl.moist` (owner Pbl). Operators `radiation` (components `Rad`) and `pbl` (components `Pbl`); step 60 s over the model's 600 s.

`Rad.heat`'s owner is `radiation` (its component `Rad` is covered by radiation's selector, spec/plan.md §5.4.1).

## split

`sequence[leaf pbl BackwardEuler dt "step" dense_lu, leaf radiation ForwardEuler dt "step"]`. The pbl leaf does not advance radiation, so pbl's plan entry has `"held": ["Rad.heat"]`, its `reads` list `Rad.heat` and none of `Rad.k`, and the plan has `derived/pbl.held.esm` (kind `held`): the frozen residual document of `Rad.heat`, `FrozenEval.frozen_1` holding it. `derived/pbl.rhs.esm` declares `Rad.heat` as `{"type": "unknown", "default": 0.0}` with `D(Rad.heat) = 0.0` in place of its definition and declares no `Rad.k`; pbl's band list has only `(Asm.T, Asm.T)` and `(Asm.q, Asm.q)` (no band into `Rad.heat`), so its Jacobian is `-c` on both rows: the step is linear and BackwardEuler's Newton iteration converges at once. Radiation reads no observed of pbl and holds nothing. Run: each step `T₁ = (T + Δ(295 c + f h(T)))/(1 + Δ c)`, `q₁ = (q + 0.015 Δ c)/(1 + Δ c)`, then `T₂ = T₁ + Δ h(T₁)` (both runtimes' `held_runtime` tests).

## frozen

`leaf pbl BackwardEuler dt "step" dense_lu, frozen [radiation]`. A frozen operator is not advanced by the leaf, so pbl holds `Rad.heat` here too; radiation runs only frozen, so it has no Jacobian document (D151). Run: each step `T₁ = (T + Δ(295 c + f h(T) + h(T)))/(1 + Δ c)`.

## together

`leaf [pbl, radiation] BackwardEuler dt "step" dense_lu`: the leaf advances radiation, so nothing is held and the plan has no `held` key and no held-values document; pbl's band list has the band `(Asm.T, Asm.T)` through `Rad.heat`.

## split_linearized

(D166) `split` with the pbl leaf's `implicit_solve: "linearized"`: one linearly implicit step per macro step, `Rad.heat` held. The resolved leaf keeps `implicit_solve`. Given the held value the step is linear in `T`, so it is `split`'s step: `T₁ = T + Δ (295 c - c T + f h(T))/(1 + Δ c)`.

## together_linearized

(D166) `together` with `implicit_solve: "linearized"`: one linearly implicit step through `Rad.heat`, `T₁ = T + Δ F(T)/(1 - Δ J(T))` with `F = c (295 - T) + (1 + f) h(T)` and `J = -c - (1 + f) k (2T - 250)/290`, which converged BackwardEuler would iterate on.
