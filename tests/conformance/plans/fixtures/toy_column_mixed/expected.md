# toy_column_mixed: expected plan contents

The model: one component `Col` over `x × lev` = 2 × 3, with `lev_nodes` (4) the faces of `lev` and `bin` (2), `comp`
(2) and `soil` (2) other index sets. `r` (`x × lev × bin × comp`) and `n` (`x × lev × bin`) are a particle mass and
number with mixed shapes, `w` (`x × lev_nodes`) a face state: `D(r)[i,k,b,c] = -a (r[i,k,b,c] - r[i,k-1,b,c]) - e
n[i,k,b] r[i,k,b,c] + g q[i,k]` (`-a r[i,1,b,c]` at the bottom), `D(n)[i,k,b] = -s n[i,k,b] - f (w[i,k+1] - w[i,k])
+ h Tsk[i]`, `D(w)[i,k] = -d (n[i,k,1] - n[i,k-1,1]) - c w[i,k]` at the interior faces and `-c w[i,k]` at the bottom
and top faces. `q` (`x × lev`) relaxes to `n[i,k,1]/100`, `Ts` (`x × soil`) to the lowest `r[i,1,1,1]`, and `Tsk`
(`x`) to `Ts[i,1]`. `step.dt` 0.25 over `solver.time_span` 0–1.

**Operators**, by `variables` selectors: `mix` (writes `Col.n`, `Col.r` and `Col.w`, reads `Col.q` and `Col.Tsk`),
`land` (writes `Col.Ts` and `Col.Tsk`, reads `Col.r`) and `phys` (writes `Col.q`). `mix` and `land` are `{"class":
"column"}` (`land` reads the lowest level of `r`), `structure.column` `{"axis": "lev", "faces": ["lev_nodes"], "kl":
K, "ku": K, "other": ["bin", "comp", "soil"]}` with `K` 1 for `mix` and 0 for `land`. `structure.column.other` lists
the model's other axes (D191): the runtime's column storage keeps a state's elements along them inside a level (`r`'s
bins and components beside `n`'s bins), or in the column's border for a state without a vertical axis (`Ts`, `Tsk`).
`phys` is pointwise and runs only frozen in every case. Its `structure.class` is `general` and it has no factorization block (D195).

## mixed

`axes` `{"horizontal": ["x"], "vertical": "lev", "faces": {"lev_nodes": "lev"}}`. One leaf, `mix` with `frozen:
["land", "phys"]`, TRBDF2 at `dt: "step"`, `linsolve` `{"banded": {}}`, `reltol` 1e-10, `abstol` 1e-12. The runtime's
column storage has 2 columns of 22 DOFs (each level `n`'s 2 bins, `r`'s 4, `w`; the top face alone), `kl = ku = 13`
(`n` at level k reads `w` at face k + 1; `w` at face k reads `n` at level k − 1), and `q`, `Ts` and `Tsk` decoupled
(frozen-only, D153), with `r`'s rows coupled to `q` and `n`'s to `Tsk`. `land` and `phys` are run only frozen, so
they have no Jacobian document (D151).

## linearized

As `mixed` with BackwardEuler and `implicit_solve: "linearized"` (D166).

## bordered

As `mixed` with the leaf `["mix", "land"]` and `frozen: ["phys"]`: `Ts` and `Tsk` are written by a leaf operator and
have no vertical axis, so each column's border holds its 3 of them (D191), solved through the Schur complement of the
column's band; `q` stays decoupled.

## auto

As `bordered` with Rodas4, adaptive, `reltol` 1e-8, `abstol` 1e-10, and `linsolve` omitted: the stiff column leaf
resolves to `{"banded": {}}` (spec/plan.md §5.5.3), which the runtime now builds.

## single

As `bordered` with `"horizontal": []`: `x` is an other axis, listed in `structure.column.other`, so the leaf is one
column of 44 DOFs (each level holds every `x`), `kl = ku = 26`, with a border of 6 (`Ts` and `Tsk` at every `x`).

Each case is run banded against `dense_lu` in both runtimes and agrees to 1e-12.
