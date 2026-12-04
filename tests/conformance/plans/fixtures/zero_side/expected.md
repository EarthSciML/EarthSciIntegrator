# zero_side: expected plan contents

Issue #136's reproduction (D180, spec/methods.md §16.3). `M.s` and `M.q` are exactly 0 and stay 0 (`D(s) = D(q) = 0`). `M.c`, `M.d`, `M.e` and `M.f` start at 1 and change at a rate an `ifelse` of a comparison of `M.s` or `M.q` with 0 decides: `s > 0` (−0.1 when true), `q >= 0` (0.1), `0 < s`, the flipped form of `s > 0` (−0.1), and `s >= 0` (0.1). As written the comparisons are false, true, false and true, so `c(10) = 1`, `d(10) = 2`, `e(10) = 1` and `f(10) = 2`.

**Operator `m`.** kind `rhs`, locality `pointwise`, `reads` `["M.q", "M.s"]`, which every right-hand side reads only in a condition, so its structure is `empty` with no bands (spec/plan.md §8.1 `non_empty` passes). `linear_in_u` true, `depends_on_t` false. One term per written state, `M.c`, `M.d`, `M.e`, `M.f`. The derived right-hand side writes each comparison as the model does: the runtime, not the planner, finds the switching surfaces (spec/methods.md §16.1).

## tsit5

The issue's run config: a Tsit5 leaf over the whole step (`dt` 10), `reltol` 1e-6, `abstol` 1e-10, `dt_scope` `global`, so the leaf has switching surfaces: one for the site of `M.s > 0` (of which `0 < M.s` and `M.s >= 0` are cells) and one for `M.q >= 0`. At run time each starts on its zero side: −1 for `M.s > 0` and +1 for `M.q >= 0`. Neither side's field moves `s` or `q`, so each keeps that side: `c(10) = 1`, `d(10) = 2`, `e(10) = 1`. `M.s >= 0` is held on its site's side, −1, so `f(10) = 1`, where as written it would be 2 (D180).

**Derived.** m.jacobian.esm, m.rhs.esm.

## forward_euler

The same model on a fixed-step `ForwardEuler` leaf (`dt` 1), which locates no surfaces (spec/methods.md §16.7) and evaluates every comparison as written: `c(10) = 1`, `d(10) = 2`, `e(10) = 1`, `f(10) = 2`. The derived documents are the `tsit5` case's.

**Derived.** m.jacobian.esm, m.rhs.esm.
