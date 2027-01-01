# handed_observeds: expected plan contents (D262)

Model components `R`, `X`, `Y`, `Z` and `W`. `R` has the parameter `a` 0.8 and the observeds `c = 0.5·a`, `q = c·exp(−X.x)`, `p = c·exp(−X.x)` (the same tree under another name), `q2 = 2·q` and `r = q + Y.y`; `X` has the state `x` (0.5) with `D(x) = 0.3·x`; `Y` the state `y` (1.0) with `D(y) = −R.q·y`; `Z` the state `z` (0.2) with `D(z) = R.p − R.r·z`; `W` the state `w` (0.0) with `D(w) = 0` and the observed `src = R.q2 + w`.

## handed

Operators `dx`, `dy`, `dz` (components X, Y, Z) and `hold`, a map `{"W.w": "W.src"}`; `step.dt` 0.25 over [0, 2]; `sequence[leaf dx ForwardEuler dt "step", leaf dy ForwardEuler dt "step", leaf dz ForwardEuler dt "step", map hold]`.

`q` and `p` read the state `X.x`, which only `dx` (child 0) writes, and `c`, which reads only a parameter (so it does not stop them being handed, though it is not handed itself: it reads no state); their definitions are one tree, so they have one identity (spec/plan.md §6.14). The readers are the right-hand-side documents of the three leaves (non-root one-step ForwardEuler leaves, evaluated only at their entry states) and the map document. `dy.rhs.esm` defines `q`, `dz.rhs.esm` `p` and `q` (through `r`), `hold.map.esm` `q` (through `q2`); `r`, which reads `Y.y` (written by `dy`), and `q2` are each defined by one reader only. So the one span is that identity's, from child 1 to child 3, and its name is the least of the frontier names, `R.p`. The frontiers are `{R.q}` in `dy.rhs.esm` and `hold.map.esm` and `{R.p, R.q}` in `dz.rhs.esm`. The plan has

```
"handed": [{"node": "root", "from": 1, "to": 3, "document": "derived/root.1.handed.esm",
            "observeds": ["R.p"],
            "readers": {"derived/dy.rhs.esm": {"R.q": "R.p"}, "derived/dz.rhs.esm": {"R.p": "R.p", "R.q": "R.p"},
                        "derived/hold.map.esm": {"R.q": "R.p"}}}]
```

and `derived/root.1.handed.esm`, kind `handed` with no operator: a map document of the list `[R.p]` (`FrozenEval.frozen_1`), which defines `p` and `c`. The kept pass (§6.12) runs after the handed pass. Since `c` reads only the parameter `a`, `kept` lists `R.c`. The handed document and the split Jacobians for `dy` and `dz` read it as a kept value (D267). In each reader every frontier observed is declared `{"type": "unknown", "default": 0.0}` with the equation `D(·) = 0` in place of its definition; `dz.rhs.esm` keeps `r`'s definition, which reads the state `R.q`, and `hold.map.esm` keeps `q2`'s. The Jacobian documents and `dx.rhs.esm` are as without the pass. At runtime the two plans give the same bits (rust tests/handed_observeds_runtime.rs, julia test/handed_observeds_runtime.jl).

## unhanded

The same run config with `"passes": {"handed_observeds": false}`: no `handed`, no handed document, and every document as without the pass.

## switching

The model `switching.esm` is `model.esm` with `D(y) = ifelse(y > 0.5, −R.q·y, 0)` and `D(z) = ifelse(z < 0.25, R.p − R.r·z, 0)`. `dy` keeps its ForwardEuler leaf with `dt` "step"; `dz` is an adaptive `Tsit5` leaf. A leaf with a `dt` locates no switching surface, so `dy.rhs.esm` is a reader although its operator has no held inputs and its document has an `ifelse`. The adaptive leaf locates `dz`'s surface from `dz.rhs.esm` as written, so that document is not a reader and keeps its definitions of `p`, `q` and `r` (spec/plan.md §6.14, "Switching surfaces"). The map still reads `q` through `q2`:

```
"handed": [{"node": "root", "from": 1, "to": 3, "document": "derived/root.1.handed.esm",
            "observeds": ["R.q"],
            "readers": {"derived/dy.rhs.esm": {"R.q": "R.q"}, "derived/hold.map.esm": {"R.q": "R.q"}}}]
```

## last_pass

The model `last_pass.esm` is box_relax_last's `Salt` with the observed `twice = 2·W` and three states without a tendency, `A`, `B` and `C`, whose map sources `A_src = 1 + twice`, `B_src = 10 + twice` and `C_src = 100 + twice` read it. The schedule is `sequence[map first (A), map second (B), solve salt, map third (C)]`, and the solve's `last_pass` is `{"Salt.W": "Salt.L"}`: the solve writes `W`, which it names as a key only. So the span of `twice` closes after child 2 (spec/plan.md §6.14): it holds the first two maps, and `third.map.esm` keeps its own definition:

```
"handed": [{"node": "root", "from": 0, "to": 1, "document": "derived/root.0.handed.esm",
            "observeds": ["Salt.twice"],
            "readers": {"derived/first.map.esm": {"Salt.twice": "Salt.twice"},
                        "derived/second.map.esm": {"Salt.twice": "Salt.twice"}}}]
```

After the one step `A` is 1, `B` 10 and `C` 100 + 2·`W` with the `W` the solve left. A span through child 3 would give `C` = 100, from the `W` before the solve.
