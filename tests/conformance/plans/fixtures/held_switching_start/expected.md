# held_switching_start: expected plan contents

Model: scalar states `Rad.y` (1), `M.x` (1) and `S.c` (0). `Rad.heat = 0.5 y` and `D(y) = -heat`; `D(x) = Rad.heat`; `D(c) = ifelse(M.x > 1, 2, 1)`. Operators `rad`, `m` and `s`, one per component; one step of 1.

`Rad.heat`'s owner is `rad`, which the adaptive leaf over `m` and `s` does not advance, so m's plan entry has `"held": ["Rad.heat"]` and the plan has `derived/m.held.esm`. `s` reads the state `M.x`, no observed of another operator, and holds nothing. It has the leaf's one switching surface, `x > 1`. (An adaptive leaf refuses an operator that has both, spec/plan.md §5.4.1.)

Run, in both cases: `x` starts exactly on the surface, whose zero side is -1, where the comparison is false as written (spec/methods.md §16.3). The rate of `x` is `Rad.heat`, 0.5 on either side, so the leaf starts on side +1 (§16.4). This decision evaluates `m`'s right-hand side, so the held value is evaluated before it (spec/plan.md §5.4.1). The end state is `x = 1 + 0.5 = 1.5` and `c = 2`, then `y = 1 - 0.5 = 0.5`. A leaf that starts on side -1 locates a crossing within rounding of the start and corrects itself, so the end state shows the wrong start only to rounding; what shows it is a first accepted step of that size.

## rodas4

`sequence[leaf [m, s] Rodas4 (adaptive, dense_lu), leaf rad ForwardEuler dt "step"]`.

## tsit5

As rodas4, the leaf Tsit5.
