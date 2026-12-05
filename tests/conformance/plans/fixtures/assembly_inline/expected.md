# assembly_inline: expected plan contents (D144, D145)

Model: `Asm` holds scalar states `T`, `q`; its observeds sum the processes' tendencies, which reach it through `variable_map` couplings: `dT = conv_dT` (Conv's converted tendency), `dT_phys = rad_heat + pbl_heat`, `dq_phys = pbl_moist + mp_moist`, `dq = dq_phys`. `Conv` (a moist-theta-like conversion) defines `dT = (1 + eps·q_in)·dT_phys_in + eps·T_in·dq_phys_in`. `Rad`, `Pbl`, `Mp` compute the tendencies from `Asm.T`, `Asm.q`.

All cases name `inline: ["Asm", "Conv"]`, so the terms (§5.1.1) are, in order:

| variable | summand | owner |
|---|---|---|
| Asm.T | `(1 + Conv.eps·Asm.q)·Rad.heat` | Rad |
| Asm.T | `(1 + Conv.eps·Asm.q)·Pbl.heat` | Pbl |
| Asm.T | `Conv.eps·Asm.T·Pbl.moist` | Pbl |
| Asm.T | `Conv.eps·Asm.T·Mp.moist` | Mp |
| Asm.q | `Pbl.moist` | Pbl |
| Asm.q | `Mp.moist` | Mp |

(the couplings' parameters flatten to the variables they map; the states are scalars, so no term is written cell by cell). Operators' `writes`: radiation `[Asm.T]`, pbl and microphysics `[Asm.T, Asm.q]`; every leaf's `dt_scope` resolves to `global` (scalar states, D147). Without `inline` both states would have one term each, owned by `Asm`, and the `components` selectors below would match nothing. `rhs_sum` compares the documents with these expanded terms.

## by-process

Operators `radiation` (Rad), `pbl` (Pbl), `microphysics` (Mp); `sequence[leaf [radiation, pbl] Rodas4, leaf microphysics Rodas4]`.

## frozen

`sequence[leaf radiation ForwardEuler dt "step" frozen [pbl], leaf microphysics ForwardEuler dt "step"]` (D145).

## frozen_auto

`sequence[leaf radiation "auto" frozen [pbl], leaf microphysics ForwardEuler dt "step"]` (D151): pbl runs only frozen, so the plan has no `derived/pbl.jacobian.esm`, `validation` lists `non_empty` for pbl, as for every operator (D188), the golden has no `validation/pbl.bandvalues.json`, and pbl's stiffness, which no rule 1–3 classifies, is `{"class": "nonstiff", "source": "frozen"}`. The `frozen` case's pbl has none of the Jacobian's artifacts either; its stiffness stays `run_config` (rule 1, its leaf names ForwardEuler).

## together_scaled

`together` with `sampling_scale: {"Asm.T": 300, "Asm.q": 0.002}` (D152): the plan is `together`'s but for `inputs.run_config`, and the band-value files' sampled `Asm.T` and `Asm.q` lie in [150, 450) and [0.001, 0.003).

## together

`sequence[leaf [radiation, pbl] ForwardEuler dt "step", leaf microphysics ForwardEuler dt "step"]`; with ForwardEuler a frozen operator's step equals advancing it in the leaf, so `frozen` and `together` run to the same state (rust tests/frozen_runtime.rs).
