# forcing_box: expected plan contents

The model (`model.esm`): an hourly two-record field `Met.F[rec, gx]` on a grid of 12 cells (`tests/conformance/toys/data/data_box/field12_*.nc`, written by `toys/make_data.py`), blended by `Met.w`, and three decays of three cells each that read it at different cells: `A.a[i]` at cells `i + 2` (3–5), `B.b[i]` at `i + 9` (10–12, the grid's last cells) and `C.c[i]` at `ifelse(i + 11 > 12, i - 1, i + 11)` (12, 1, 2: an index that wraps around the grid). `A` also gains `0.1 (b + c)`, so the functional, the sum of `A.a` at the end, reads all three. Operators `a`, `b` and `c` take components `A`, `B` and `C`; the run is [79200, 90000] s (22 h to 25 h) (`solver.time_span`), with an adjoint with respect to `u0` and `forcing:Met.F`.

## tsit5

One `Tsit5` leaf advances operators `a`, `b` and `c` (a single leaf, since `A` reads `B` and `C`). Each operator gets `<op>.vjp_forcing.esm` (spec/plan.md §6.6), its output `_vjp_Met_F` written over its box (§6.6, D286), and its plan entry's `boxes`:

- `a`: `{"offset": [0, 2], "shape": [2, 3]}`: both records, cells 3–5; the output's second dimension is the new index set `_vjp_Met_F_d2` of size 3.
- `b`: `{"offset": [0, 9], "shape": [2, 3]}`: cells 10–12, at the edge of the grid.
- `c`: `{"offset": [0, 0], "shape": [2, 12]}`: the wrapped index is an `ifelse`, which the box cannot bound, so the output keeps the whole grid and its document is EarthSciASTDiff's as written.

No reverse step forms the operators' Jacobians, so each also gets its state product `<op>.vjp_u.esm` (spec/plan.md §6.6). The other cases' operators get none, `c` of `imex_linearized` excepted.

## rosenbrock

As `tsit5` with the leaf advanced by `Rosenbrock23`: each operator also gets `<op>.hess_forcing.esm` and, since its right-hand side reads `t` through `Met.w`, `<op>.ft_vjp_forcing.esm`, each with the box of its `vjp_forcing` (`_hvp_Met_F` over `_hvp_Met_F_d2` for `a` and `b`; the whole grid for `c`).

## backward_euler_linearized

As `tsit5` with the leaf advanced by `BackwardEuler` with `implicit_solve: "linearized"` and `dt` 900: the linearized step's reverse step is spec/adjoint.md §4.2 with one stage, so each operator also gets `<op>.hess_forcing.esm` with one stage pair (`mu` `[{…_mu1_…}]`, `w` `[{…_w1_…}]`) and the box of its `vjp_forcing`, though each right-hand side is linear in the state (spec/plan.md §6.6). There is no `ft_vjp_forcing` (nor `ft_vjp_u`): that step takes no time derivative. The right-hand sides read no parameter of `wrt` and are linear in the state, so there is no `hess_p` or `hess_u`.

## imex_linearized

As `tsit5` with the leaf advanced by `IMEXEuler`, `imex` `{"implicit": ["a", "b"]}`, `implicit_solve: "linearized"` and `dt` 900: `a` and `b`, in the implicit part, get `hess_forcing` as in `backward_euler_linearized`; `c`, in the explicit part, gets none, but the state product `c.vjp_u.esm`.
