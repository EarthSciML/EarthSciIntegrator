---
title: "Toy problems and the M1 conformance cases"
---

**Status:** M1 draft, 2026-10-23; §4 (the `.esm` versions and the M2 end-to-end cases) added 2026-10-25; §5 (reseact-shaped problems for partitioning, M3) added 2026-11-24. Normative for both implementations.

M1's gate (architecture §14) is conformance tiers 2 and 3 on toy problems. The problems are written by hand in each language behind the operator interface ([`operator-interface.md`](/spec/operator-interface/)), not compiled from `.esm` documents (D53): at M1 Rust had no public reentrant right-hand side (U4, since released in EarthSciAST 0.5.0). `.esm` versions of the same problems join the suite at M2 (§4), planned and run end to end, and must give the same results.

Each problem below fixes its equations, operators, layout, parameters, initial state and interval exactly. Both implementations MUST implement every listed operator call (operator-interface.md §3) with hand-derived derivatives, not automatic differentiation, so the derivatives themselves are under test. The Julia implementation's ForwardDiff Jacobian of `rhs` is a test oracle for them.

Indices are 0-based. "Cell" coordinates are $x_c = (c + \tfrac12)/\text{ncells}$. The names given to state components ($y$, $\mathrm{O_3}$, $A$, …) are the variable names a run config uses for them, for example in `adjoint.functional`; a problem with cells has one index set, `cell`. At M1 every toy leaf runs with `dt_scope: global` (tape.md covers no other scope until M3), whatever D17's default for its locality. Toy operators carry no locality, so at M1 an `imex` partition (spec/run-config.md §4.5) names operators only, and a locality name in it is refused. A problem's operators exist under the names given here, so a case's run config names them in its schedule and has no `operators` key.

## 1. Problems

### 1.1 `forced_decay`

A linear, non-autonomous scalar problem with an exact solution. It tests convergence order for every method, the stage-time arguments $t_n + c_i h$, and Rosenbrock's $f_t$ term.

- State: $u \in \mathbb{R}^1$, `dense`. Parameters $p = (k, \omega) = (2, 3)$. Interval $[0, 2]$, $u(0) = 1$.
- One operator, `decay`: $u' = -k u + \sin(\omega t)$. `depends_on_t` = true, `linear_in_u` = true.
- Exact solution, with $A(t) = \dfrac{k \sin \omega t - \omega \cos \omega t}{k^2 + \omega^2}$:
  $u(t) = \big(u(0) - A(0)\big) e^{-kt} + A(t)$.

### 1.2 `van_der_pol`

Nonlinear, so the second-order terms of Rosenbrock adjoints are nonzero.

- State: $u = (y, z)$, `dense`. Parameter $p = (\mu)$. $u(0) = (2, 0)$.
- One operator, `oscillator`: $y' = z$, $\ z' = \mu (1 - y^2) z - y$. `depends_on_t` = false, `linear_in_u` = false.
- Variants: **`nonstiff`**, $\mu = 1$ on $[0, 6.3]$; **`stiff`**, $\mu = 1000$ on $[0, 1]$.

### 1.3 `robertson`

Classic stiff kinetics with a conservation law.

- State: $u = (y_1, y_2, y_3)$, `dense`. Parameters $p = (k_1, k_2, k_3) = (0.04,\ 3\times10^{7},\ 10^{4})$. Interval $[0, 40]$, $u(0) = (1, 0, 0)$.
- One operator, `kinetics`:
  $y_1' = -k_1 y_1 + k_3 y_2 y_3$, $\ y_2' = k_1 y_1 - k_3 y_2 y_3 - k_2 y_2^2$, $\ y_3' = k_2 y_2^2$.
- Invariant: $y_1 + y_2 + y_3 = 1$.

### 1.4 `photostationary_cells`

A batch of independent cells with time-varying photolysis: the shape of reseact's chemistry. It tests `block_diagonal` layout and batched block LU, and gives each cell different stiffness over time.

- State: `block_diagonal`, ncells = 16, n = 3; species order $(\mathrm{NO_2}, \mathrm{NO}, \mathrm{O_3})$, species-major (operator-interface.md §2). Parameters $p = (j_0, k, \omega) = (10^{-2},\ 4.4\times10^{-4},\ 2\pi/3600)$. Interval $[0, 3600]$. Initial state in every cell: $(10, 5, 40)$.
- One operator, `photochemistry`. With $\varphi_c = 2\pi c/\text{ncells}$ and $j_c(t) = \tfrac12 j_0 \big(1 + \sin(\omega t + \varphi_c)\big)$, and $r_c = j_c\,\mathrm{NO_2} - k\,\mathrm{NO}\,\mathrm{O_3}$ in cell $c$:
  $\mathrm{NO_2}' = -r_c$, $\ \mathrm{NO}' = r_c$, $\ \mathrm{O_3}' = r_c$.
  `depends_on_t` = true, `linear_in_u` = false.
- Invariants per cell: $\mathrm{NO_2} + \mathrm{NO}$ and $\mathrm{NO_2} + \mathrm{O_3}$.

### 1.5 `advection_reaction`

Two operators that do not commute, for splitting order, `subcycle`, and adjoints through `sequence` and `strang`.

- Periodic 1-D grid, ncells = 64, $\Delta x = 1/64$. Species $(A, B)$, species-major. Parameters $p = (v, k_1, k_2) = (1, 50, 25)$. Interval $[0, 0.5]$. $A(0) = 1 + \tfrac12 \sin(2\pi x_c)$, $B(0) = 0$.
- Operator `transport` (`dense` structure): first-order upwind advection of $A$ only, $A_c' = -v\,(A_c - A_{c-1})/\Delta x$ with $A_{-1} \equiv A_{63}$. $B$ does not move. `linear_in_u` = true.
- Operator `reaction` (`block_diagonal`, n = 2): $A' = -k_1 A + k_2 B$, $\ B' = k_1 A - k_2 B$. `linear_in_u` = true.
- Invariant: $\sum_c (A_c + B_c)$.
- Because $B$ does not advect, the operators do not commute, so Lie splitting has a first-order and Strang a second-order splitting error.

### 1.6 `source_decay_map`

A leaf and a map in sequence, with an exact discrete solution. It tests `map`, `bind_dt` and the map adjoint.

- State: $u \in \mathbb{R}^1$, `dense`. Parameters $p = (a, r) = (1, 0.5)$. Interval $[0, 4]$, $u(0) = 0$.
- Operator `source`: $u' = a$.
- Map operator `decay`: $u \leftarrow u\, e^{-r \Delta}$, with $\Delta$ the length of the map node's interval (spec/run-config.md §4.4).
- With schedule `sequence[leaf source (ForwardEuler, dt "step"), map decay]` and macro step $\Delta$, the exact discrete solution is $u_{n+1} = (u_n + a\Delta)\, e^{-r\Delta}$.

### 1.7 `cubic_roots` (M4b)

An unbounded `solve` per cell with an exact answer. It tests `newton`, `ptc`, the diagonal pairing (spec/plan.md §5.9) and the residual document.

- Unknown $z \in \mathbb{R}^4$ over index set `cell`, an algebraic unknown with `default` 0; parameter $c_i = i$.
- Algebraic equation `0 ~ c - z - z^3` (elementwise), so $g = c - z - z^3$ and $\partial g_i/\partial z_i = -1 - 3z_i^2 < 0$.
- Roots: $z = (0.6823278038280193,\ 1,\ 1.2134116627622296,\ 1.378796700129551)$.

### 1.8 `box_lcp` (M4b)

A bounded `solve` with both bounds active (D95). It tests the projected and semismooth methods, a referenced upper bound and the active set.

- Unknown $z \in \mathbb{R}^2$ over index set `k`, `lb` 0, `ub` the parameter $z_{\max} = (0.25,\ 10)$ (a reference), `default` 0.
- One array algebraic equation `0 ~ b - A z`, written as a `faq` over `k` with the product contracted over a second index, $b = (1, -2)$, $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$, so its one residual block pairs with $z$ by a diagonal band whose column index is contracted (spec/plan.md §5.9.4).
- Solution $z = (0.25,\ 0)$: $z_1$ at its upper bound with $g_1 = 0.5 \ge 0$, $z_2$ at its lower bound with $g_2 = -2.25 \le 0$; nondegenerate. Active set: `upper` [0], `lower` [1].
- *Informative.* The same system written as two scalar unknowns and two scalar equations, each reading both, has two diagonal pairings that give different answers, and is refused (`solve_pairing_ambiguous`, spec/plan.md §5.9.6); it is the refusal fixture for that code.

### 1.9 `phase_joint` (M4b)

A joint bounded solve of an unbounded and a bounded unknown of different shapes, the form MOSAIC's Kelvin and MESA solves take when solved together (D120).

- Index sets `cell` (2) and `salt` (2). Unknowns: water $w$ over `cell`, unbounded; solid $s$ over `cell` × `salt`, `lb` 0. Both `default` 0 except $w$, `default` 1.
- Parameters: totals $T = \begin{pmatrix} 2 & 1 \\ 0.5 & 1 \end{pmatrix}$ (cell × salt), $K = (1, 10)$, $\kappa = 0.5$.
- Algebraic equations: `0 ~ κ Σ_j (T_j - s_j) - w` over `cell`, and `0 ~ (T_j - s_j)/(K_j w) - 1` over `cell` × `salt` (the rate $S - 1$).
- Solution: cell 1, $w = 1$, $s = (1, 0)$ (salt 1 saturated, salt 2 at $S = 0.1$); cell 2, $w = 0.75$, $s = (0, 0)$ ($S = (0.667, 0.133)$). The pairing is unique by extents: the `cell` residual with $w$, the `cell` × `salt` residual with $s$.

### 1.10 `robertson_dae` (M4b)

§1.3 as an index-1 DAE (D122): $y_3$ is an algebraic unknown and its equation is the conservation law `0 ~ 1 - y1 - y2 - y3`; $y_1$, $y_2$ keep §1.3's equations. A `coupled` node with `Rodas4`, `TRBDF2` or `Kvaerno4` integrates it; the reference is §1.3's solution, whose $y_1, y_2$ the DAE matches to the integration tolerance and whose $y_3$ it matches exactly up to the conservation law. Its initial state $y_3 = 0$ is consistent; a variant with the `default` of $y_3$ set to 0.5 tests the consistent initialization (§14.4 of spec/methods.md), which must return $y_3 = 0$ before the first step.

### 1.11 `picard_roots` (M4b)

A `picard` solve per cell, and `converged.rel_change`. It tests the frozen documents (spec/plan.md §6.5, D124).

- Unknown $z \in \mathbb{R}^4$ over index set `cell`, an algebraic unknown with `default` 0; parameter $c_i = i/4$; observed $\nu = 1 + z^2$ (elementwise).
- Algebraic equation `0 ~ c - ν z`, written with its unknown on the left (`ν z - c ~ 0`), so $g = c - z - z^3$.
- Picard freezes $\nu$: its Jacobian is $-\nu$, and the iteration is $z \leftarrow c/(1 + z^2)$, which contracts at rate $2c z/(1+z^2)^2$ at the root, 0.64 in the slowest cell.
- Roots: $z = (0.2367329038645632,\ 0.4238537990697833,\ 0.5673642266809228,\ 0.6823278038280195)$.
- Variant `picard_stiff.esm` (D139): $c_i = 2.5 i$, roots $(1.1147471097045167, 1.5159802276928207, 1.787609408374904, 2)$, where plain Picard diverges (its rate $2z^2/(1+z^2)$ exceeds 1 at every root); case `underrelax_frozen` recovers with $\nu$ under-relaxed by 0.5.
- Variant `picard_faces.esm` (D137): the same over `cell` × `face` (2 × 2), $c = ((0.25, 0.5), (0.75, 1.0))$ (rows by cell), so the same four roots; case `l1_by_face` converges on the relative change of $\nu$ under `norm: {"l1_by": "face"}` (`stride` 2, `count` 2).

### 1.15 `freeze_relax` (D189)

A leaf's `freeze` (spec/run-config.md §4.2). Fixture `toy_freeze_relax`.

- States $a$ (a particle's dissolved amount, $a(0) = 1$) and $g$ (the gas, $g(0) = 3$); $a' = k(g - h a)$, $g' = -a'$, with $k = 0.5$ and the observed effective Henry's constant $h = H_0(1 + c\,a)$, $H_0 = 2$, $c = 0.3$. One `BackwardEuler` leaf with `implicit_solve` `linearized`, `dt` `step`, `step.dt` 1 on $[0, 2]$.
- Case `frozen` (`freeze: ["Box.heff"]`): each step is backward Euler of the linear relaxation with $h$ at the step's start, $x = 1 + k\,h(a_n)$, $g_{n+1} = (T - a_n/x)/(1 + k/x)$, $a_{n+1} = (a_n + k\,g_{n+1})/x$, $T = a_n + g_n$ (MOSAIC's `ASTEM_semi_volatiles` with one section); case `unfrozen`: the linearized step with the full Jacobian, which differs.

### 1.13 `solve_limit` (M4b)

Step limits evaluated after a solve node (`step.after`, D138). Fixture `toy_solve_limit`.

- Scalar algebraic unknown $z$ (`default` 0) with `z + z^3 ~ c`, $c = 1$, so $z = 0.6823278038280195$; state $x$, $x(0) = 1$, $x' = -z x$; the observed step limit $\mathrm{lim} = 0.1/(z + 0.01)$; `step.limits` `["Box.lim", {"max": 1}]`, `resolution` 0.01, on $[0, 1]$.
- Schedule `sequence[solve z (id z_solve, newton), leaf x ForwardEuler dt step]`.
- Case `after` (`step.after: "z_solve"`): every macro step sees the solved $z$, $\mathrm{lim} = 0.14444$, floored to 0.14: seven steps of 0.14 (reason `Box.lim`), then 0.02 (`tstop`); $x(1) = (1 - 0.14 z)^7 (1 - 0.02 z)$. Case `before` (the default): the first step sees the warm start $z = 0$, $\mathrm{lim} = 10$, so one step of 1 (`max`); $x(1) = 1 - z$.

### 1.14 `subcycle_limit` (D182)

An adaptive `subcycle` sized by an expression limit after its leading solve (spec/run-config.md §3.4, §4.8). Fixture `toy_subcycle_limit`.

- Index set `cell` (3). Algebraic unknown $z$ (`default` 0) with `z + z^3 ~ c`, $c = (0.25, 1, 2)$, so $z = (0.2367329038645632, 0.6823278038280195, 1)$; state $x$, $x(0) = 1$, $x' = -z x$; observed $k = z + 0.01$. On $[0, 1]$ with `step.dt` 1.
- Schedule: `subcycle` over `sequence[solve z (id z_solve, newton), leaf x ForwardEuler dt step]`, `limits` `[{"name": "zlim", "expr": 0.1/Box.k}, {"max": 1}]`, `resolution` 0.01.
- Case `after` (`after: "z_solve"`): every substep sees the solved $z$; `zlim` is the minimum over the cells, $0.1/1.01 = 0.0990$, floored to 0.09: eleven substeps of 0.09, then 0.01 (`remaining`); $x_i(1) = (1 - 0.09 z_i)^{11} (1 - 0.01 z_i)$, and each solve record carries its substep's 0.09 or 0.01. Case `before` (no `after`): the first substep sees the warm start $z = 0$, so $k = 0.01$, `zlim` 10, and one substep of 1 (`max`); $x_i(1) = 1 - z_i$. Case `scalar`: as `after` with the limit written as `0.1` over the `faq` maximum of $k$, a scalar expression. Case `after_map` (D196): as `after` with the map node `seed` ($x \leftarrow k$, no `bind_dt`) between the solve and the leaf, `after: "seed"`, the limit `xlim` $= 0.1/x$ (its minimum over the cells), `resolution` `"none"`: each substep's limit is formed on the state the map leaves, $x = z + 0.01$, so every substep but the last is $0.1/1.01$, the last the remainder $h_\text{last}$, and $x_i(1) = (z_i + 0.01)(1 - h_\text{last} z_i)$; the map's tape records carry their substep's length.

### 1.16 `subcycle_groups` (D196)

An adaptive `subcycle` with `group` and `tolerance` (spec/run-config.md §4.8, spec/methods.md §18). Fixture `toy_subcycle_groups`.

- Index set `cell` (2). Algebraic unknown $z$ (`default` 0) with `z + z^3 ~ c`, $c = (0.25, 2)$, so $z = (0.2367329038645632, 1)$; state $x$, $x(0) = 1$, $x' = -k x$ with the observed $k = s z$, $s = (1, 40)$; states $w$ and $v$, $w(0) = 0$, $v(0) = 1$, $w' = m(x_1 - w)$, $m = 0.5$, and $v' = -0.1\, x_1 v$ with the observed $x_1$, the first cell's $x$ at every cell. On $[0, 1]$ with `step.dt` 1.
- Schedule: `sequence[subcycle (id groups) over sequence[solve z (id z_solve, newton), leaf x ForwardEuler dt step], leaf [w, v] ForwardEuler dt step]`; the leaf over $w$ and $v$ reads the first cell's $x$, so it runs after the subcycle.
- Case `limits` (`group: ["cell"]`, `limits` `[{"name": "xlim", "expr": 0.1/Box.k}]`, `after: "z_solve"`, `resolution` `"none"`): each cell's substeps are $0.1/k_i$, $0.4224$ s at the first cell and $0.0025$ s at the second, the last ending at 1 by §10's stop rule; each cell's $x$, $z$ and substep count are those of a model of that cell alone under the same run config. Case `faq`: the same, the limit written as a `faq` over the cells with the output index $i$ (`reduce` `min`). Case `tolerance`: as `limits` with `tolerance` `{"reltol": 1e-3, "abstol": 1e-9}`, the limit capping each substep pair, again each cell as it is alone. Case `tolerance_whole`: no `group` and no `limits`, `tolerance` `{"reltol": 1e-4}`: one sequence of substep pairs for both cells.
- Refusals (spec/plan.md §7.1, rule 23): the leaf over $w$ inside the subcycle (`subcycle-group-coupled`), the leaf over $v$ with `freeze: ["Box.x1"]` inside it (`subcycle-group-coupled-freeze`: the frozen observed's definition reads the first cell), and a limit over the `faq` maximum of $k$ over the cells (`subcycle-group-coupled-limit`) are `subcycle_group_coupled`.

### 1.17 `resolve_decay` (D201)

An algebraic operator solved at several `solve` nodes (spec/run-config.md §4.10). Fixture `toy_resolve_decay`.

- Scalar algebraic unknown $z$ (`default` 0) with `2 z ~ x`; state $x$, $x(0) = 1$, $x' = -z$. On $[0, 1]$ with `step.dt` 0.5; every leaf is ForwardEuler with `dt` `step`.
- Case `resolve`: `sequence[solve z (id z_before), leaf x, solve z (id z_after)]`. Each macro step sets $z = x/2$, takes $x \leftarrow x - Δ z = 0.75 x$, and solves again from the $x$ the leaf left, so $x(1) = 0.75^2 = 0.5625$ and $z(1) = 0.28125$; without `z_after`, $z(1)$ would be the step's starting $0.375$.
- Case `subcycle`: `sequence[solve z (id z_start), subcycle n 2 (id substeps) over sequence[solve z (id z_sub), leaf x], solve z (id z_end)]`. Each substep of $h = 0.25$ solves $z = x/2$ and takes $x \leftarrow 0.875 x$, so $x(1) = 0.875^4 = 0.586181640625$ and $z(1) = 0.2930908203125$. The tape holds four solve records per macro step, one per node invocation, in schedule order.
- Refusals (rule 20, D201): a re-solve of `phase_joint`'s operator that lists other unknowns (`solve-nodes-unknowns-differ`) and a re-solve of `picard_roots`'s operator by `newton` after a `picard` solve that freezes `Picard.nu` (`solve-nodes-frozen-differ`) are `solve_nodes_inconsistent`; `robertson_dae`'s conservation operator in a `coupled` node and then a `solve` node (`operator-coupled-and-solved`) is `operator_advanced_twice` (rule 5).

### 1.18 `regime_switch` (D209–D211)

A subcycle with `group` and `tolerance` whose leaf reads a regime flag, held over each step-doubling trial (spec/run-config.md §4.8, spec/methods.md §18.3). Fixture `toy_regime_switch`.

- Index set `cell` (2). States $x$, $x(0) = (0, 0.5)$, $x' = s + r\,\mathrm{on}$ with the observed regime $\mathrm{on} = 1$ where $x > x_c$, else 0 ($s = 1$, $r = 3$, $x_c = 1$), so $x$ rises at 1 until it crosses $x_c$ (at $t = 1$ and $t = 0.5$), then at 4, and $x(2) = (5, 7)$; $y$, $y(0) = 1$, $y' = -k y$, $k = (2, 50)$. The observed $x_r = x / x_c$ is read by no operator. On $[0, 2]$ with `step.dt` 1.
- Schedule: `subcycle` (id `trials`) over the ROS2 leaf over $x$ and $y$ (`dt` `step`), `group` `["cell"]`, `limits` `[{"max": 0.5}]`, `resolution` `"none"`, `tolerance` `{"reltol": 1e-4, "abstol": 1e-8}`.
- Case `hold`: `tolerance.hold` `["Box.on"]`. Each trial holds the regime at its first sample, so the substep and both halves of a trial that crosses $x_c$ use one regime: a trial is not rejected for the jump between the regimes, and the cell takes fewer substeps than case `nohold`, $x(2)$ within one substep's change of slope ($0.5 \times 3$) of the exact value; $y$ is the same as without the hold. With BackwardEuler for ROS2 at reltol $10^{-6}$, the order-1 child takes over four times the substeps (D210). With `limits` `[{"max": 1}]`, the first pair of the stiff cell is estimated from $f$ (D211).
- `tolerance.first_step` (methods.md §18.3), case `hold` with `limits` `[{"max": 1}]`, the macro step: with 1, the limit, the stiff cell's first pair is rejected and shrunk, so it takes more than one pair a macro step; `"1 min"`, above the limit, is the same run and is written to the plan as 60; $10^{-6}$ takes more substeps than 1. $y(2)$ is within $10^{-2}$ relative (plus $10^{-7}$) of $e^{-2k}$ in each, as without the key.
- An overflowing trial (§18.3), case `hold` with $y' = 10^4 - e^y$, $y(0) = -1000$, `limits` `[{"max": 1}]` and `abstol` $10^6$ for $y$: once $y$ is near 0 the pair over the rest of the step puts a stage where $e^y$ overflows. The trial is rejected, and the run ends with $y(2)$ within $10^{-2}$ of $\ln 10^4$.
- Case `nohold`: no `hold`; the regime is sampled at every step's start, and the trials that cross the switch are rejected until it falls between substeps, so $x(2)$ is within $10^{-2}$ of the exact value.
- Refusals (rule 23): `tolerance.hold` naming the state `Box.x` (`subcycle-hold-not-observed`) or the unread observed `Box.xr` (`subcycle-hold-unread`), or `Box.on` in a subcycle over a leaf of `Box.y` alone when only another subcycle's leaf reads it (`subcycle-hold-read-elsewhere`), is `subcycle_hold_invalid` at the entry.

### 1.19 `regime_locate` (D212)

A subcycle with `group` and `tolerance` whose leaf reads two regime flags, located (spec/run-config.md §4.8, spec/methods.md §18.6, spec/plan.md §6.10). Fixture `toy_regime_locate`.

- Index set `cell` (2). States $x$, $x(0) = (0, 0.5)$, $x' = s + r\,\mathrm{on}$, the regime $\mathrm{on}$ written per cell as the operator reference `above(x[i], xc)`, whose definition `above(v, c)` is `ifelse(v > c, 1, 0)` ($s = 1$, $r = 3$, $x_c = 1$), so $x(2) = (5, 7)$ as in §1.18; $y$, $y(0) = 1$, $y' = -\mathrm{decay}\,(1 + \mathrm{fast})$, $\mathrm{decay} = k y$ per cell ($k = (2, 50)$), the regime $\mathrm{fast} = $ `ifelse(y < yc, 1, 0)` written elementwise ($y_c = 1/2$): $y = e^{-kt}$ until $t^* = \ln 2 / k$, then $y = \tfrac12 e^{-2k(t - t^*)}$. On $[0, 2]$ with `step.dt` 1.
- Schedule: as §1.18's, `tolerance.hold` `["Box.fast", "Box.on"]`.
- Case `locate`: `tolerance.locate` `["Box.on", "Box.fast"]`. The switching document reaches `on`'s comparison through the derived definition `above__switching_1(v, c) = v - c`, applied with the reference's bindings, and `fast`'s as $y_i - y_c$; nothing is expanded. $x(2)$ is within $6 \times 10^{-4}$ of $(5, 7)$ (the bracket and the margin past a switch, $2 \times 10^{-4}$ of a trial of at most 1, times the slope's change; D312, D303); $y(2)$ within $10^{-2}$ relative (plus $10^{-7}$) of the exact value, and its error falls as reltol goes $10^{-3}, 10^{-4}, 10^{-5}$. On two threads the run is the one-thread run, bit for bit.
- Case `hold`: no `locate`; $x(2)$ is off by up to a substep's change of slope, over $10^2$ times case `locate`'s error.
- Location variants (D214), each with $x(2)$ within $6 \times 10^{-4}$ of $(5, 7)$ and $y(2)$ within $10^{-2}$ relative (plus $10^{-7}$) of the exact value, and the location iterates counted: case `locate`, four located switches, at most 20; $y(0) = y_c$, where `fast`'s switching function is zero at the start and the first trial takes `fast` = 1 (D315; $y = \tfrac12 e^{-2kt}$), two located switches, those of `on`, at most 10; and a third regime $\mathrm{slow} = $ `ifelse(y + d fast < ys, 1, 0)` ($d = -\tfrac12$, $y_s = \tfrac14$) in `hold` and `locate`, with $y' = -\mathrm{decay}\,(1 + \mathrm{fast} + \mathrm{slow})$: `slow` switches with `fast`, its switching function jumping from $\tfrac14$ to $-\tfrac14$ there, and $y = \tfrac12 e^{-3k(t - t^*)}$ after $t^*$; four located switches, at most 24.
- Refusals (rule 23): `tolerance.locate` naming `Box.fast` with `hold` `["Box.on"]` (`subcycle-locate-not-held`), or the continuous `Box.decay` (`subcycle-locate-not-regime`), is `subcycle_locate_invalid` at the entry.

### 1.20 `regime_jump` (D215)

A located regime whose switch makes a map jump the state, and whose held regime carries the state back across the switch after the jump (spec/methods.md §18.6). The toy `tests/conformance/toys/regime_jump.esm`; the run config is written by the tests (`rust/earthsci-integrator/tests/regime_jump.rs`, `julia/EarthSciIntegrator.jl/test/tolerance_trials_runtime.jl`).

- Index set `cell` (2). States $x$, $x(0) = 1$, and $z$, $z(0) = 1$, $z' = 0$; the regime $\mathrm{poor} = $ `ifelse(x < xc, 1, 0)` written elementwise ($x_c = 0.99$); $x' = -k x\,\big((2z - 1)(1 - \mathrm{poor}) + \mathrm{poor}/2\big)$ per cell, $k = (10^{-3}, 1.3 \times 10^{-3})$; the observed $z_\text{kept} = z\,(1 - \mathrm{poor})$. Exactly: $x = e^{-kt}$ and $z = 1$ until $t^* = \ln(1/x_c)/k$ (10.05 and 7.73), then $x = x_c e^{-k(t - t^*)/2}$ and $z = 0$. On $[0, 20]$ with `step.dt` 4.
- Schedule: a subcycle with `group` `["cell"]`, `limits` `[{"max": M}]`, `resolution` `"none"` and `tolerance` `{"reltol": r, "abstol": 1e-8, "hold": ["Box.poor"], "locate": ["Box.poor"]}`, whose child is the ROS2 leaf over `Box.x` and `Box.z` (`dt` `step`, `dense_lu`, `dt_scope` `global`) and then the map `z ← z_kept`, which sets $z$ to 0 where `poor` is 1 (maps are not held).
- In the regime `poor` = 0 with $z = 0$, $x' = kx$: a run whose midpoint is past the switch, its map having set $z$ to 0 there, ends above $x_c$ in its held regime, and a run so accepted grows $x$ from then on. At the switched end of the bracket, $y_1$ and $y_2$ fall on either side of the switch (ROS2's single substep lags its two halves), giving an apparent error $E \approx 1/r$ from the jump of $z$. The runtime checks the error on the unswitched side before advancing across the bracket.
- Checks, for $M \in \{0.5, 0.45, 0.37, 0.3, 0.23, 0.17\}$ and $r \in \{10^{-3}, 10^{-4}\}$: $x(20)$ within $3 r M k$ of the exact value (the event trial passes the switch by less than $2 r$ of the trial that crossed, D312, at a rate off by $\tfrac32 k x$), and of the first case's within the two bounds' sum, $z(20) = 0$, and two located switches, one per cell. Tested at the end alone, every case ends with $x$ growing (above 0.9998 and 1.0056); an error test across the jump instead located 25 to 45 switches.
- With a Forward Euler leaf in place of ROS2 (`dt` `step`, no `linsolve`), $M \in \{0.5, 0.37, 0.23\}$ and $r = 10^{-4}$ (D223): Forward Euler's single substep decays faster than its two halves, so the check before the switch has $y_1$ past the switch and $E \approx 10^4$ from the jump of $z$. Four quarter steps stay in the old regime, so their comparison with the two halves checks the smooth error. Checks: two located switches, $z(20) = 0$, $x(20)$ within $10^{-5}$ of the exact value (first order). Rejecting the inconclusive check instead located 91 switches for two cells.
- The accompanying regression fixture `regime_event_error.esm` has $x(0)=200$, $x' = 1$, and $z' = t(t-1/2)(t-1)$ before the switch at $x=200.5$, zero after. The test sets `tolerance.error_outputs: true` so the error norm includes $z$. Forward Euler's whole and two-half estimates coincide on $[0,1]$. At $t=1/2$ an unchecked event pair would give $z=3/256$ instead of the exact $1/64$.
- In `regime_event_smooth_error.esm`, $x' = 1 - g(t)$ with $g(t) = t(t-1/2)(t-1)$, so the coarse endpoint crosses first. There are no live maps or solves and the large pre-switch error is smooth. The four-quarter check must reject the first prefix and bring the final $z$ within $5 \times 10^{-4}$ of its exact value $0.0155946$, instead of accepting the unchecked $0.0118957$.
- In `regime_event_probe_solve.esm`, a leading solve has no solution only in the small region $0.510 < t < 0.513$ and $x > 200.51$. The first coarse probe's endpoint reaches that region, and the located trajectory does not. With loose tolerances the check passes without a coarse diagnostic solve. With tight tolerances failure of the diagnostic leaves the original rejection and retry.

- In `regime_used_up.esm` (D303), an amount $s$ falls at 0.1 from 0.012 to its threshold 0.01 at $t = 0.02$ (`on`), and has then the rate $0.01\,(10^{-5} - z)$, $z$ the time since: it rises above the threshold by at most $5 \times 10^{-13}$, for $2 \times 10^{-5}$, and falls slowly after. The flag `late` switches at $t = 0.06$ and has no switching function (it compares a `floor` with `==`), so its location splits geometrically and tries points about $4 \times 10^{-8}$ after the start. One ROS2 leaf, `limits` 0.05, `reltol` $10^{-6}$, `abstol` $10^{-8}$, both flags held and located. Checks: $s(0.1)$ within $2 \times 10^{-8}$ of $0.01 + 0.01\,(10^{-5} \cdot 0.08 - 0.08^2/2)$, the integral $r$ of `late` within $10^{-7}$ of 0.04, two located switches. With the event trial ending within the location tolerance of the switch, `on` is 1 again at a tried point, which is taken for a switch: $s$ goes on falling at 0.1 until $t = 0.06$ and ends at 0.00599.
- In `regime_two_tests.esm` (D303), with the same schedule, $s$ falls at 0.1 to 0.01, where two tests of the limit written differently switch $10^{-12}$ apart: `dry` ($s \le 0.01$), which stops the fall, and `on` ($s \le 0.01$ and $100\,s > 1 - 10^{-10}$), under which it goes on. Checks: $s(0.1)$ within $1.1 \times 10^{-8}$ of 0.01, the integral $r$ of `dry` within $1.1 \times 10^{-7}$ of 0.08, one located switch. With the event trial ending within the location tolerance of the switch, `on` has switched on there; it switches off again in the next trial, which counts as repeated and is held, so $s$ falls for that whole trial.
- In `regime_threshold_start.esm` (D315), three quantities start exactly on the threshold 0 of their flags. $s' = 1 + $ `on` leaves it at once, $z' = $ `along` stays on it, and $q' = v$, $v' = -0.5$, $v(0) = 0.01$ leaves it and is back on it at $t = 0.04$ (`back`). One ROS2 leaf, `limits` 0.05, `reltol` $10^{-6}$, `abstol` $10^{-8}$, the three flags held and located, without and with `reuse_jacobian: "trial"`. Checks, at $t = 0.1$ and within $10^{-8}$: $s = 0.2$, $z = 0$, the integrals of `on`, of $1 - $ `along` and of `back` 0.1, 0.1 and 0.04; one located switch, that of `back`. A second case sets $r(0) = 1$ and `abstol` to 1000 so the first pair spans the return and is shortened to 0.04. Before entry $r' = -100(r-1)$, then $r' = 1$, so reusing the probe Jacobian changes the increment $r(0.1)-r(0)$. With the regimes of the start itself, the switches of `on` and `back` at $t = 0$ are located too.

### 1.21 `regime_fold` (D228, D303)

A located switch at a jump: the switching function of a held regime reads another regime and jumps, and a second regime switches within one location tolerance of it (spec/methods.md §18.6). The toy `tests/conformance/toys/regime_fold.esm`; the run config is written by the tests (`rust/earthsci-integrator/tests/regime_fold.rs`, `julia/EarthSciIntegrator.jl/test/tolerance_trials_runtime.jl`).

- Index set `cell` (2). State $x$, $x(0) = 0$; the regimes $\mathrm{code} = $ `ifelse(x > xc, 1, 0)`, $\mathrm{path} = $ `ifelse(code > 0.5, 1, 0)` and $\mathrm{late} = $ `ifelse(x > xc (1 + eps), 1, 0)`, each written elementwise ($x_c = (1, 1.5)$, $\epsilon = 4 \times 10^{-15}$). The rate is $x' = 1 - c\,\mathrm{path}\,(1 - \mathrm{late})$ with $c=2$. `path`'s switching function is $\mathrm{code} - 1/2$, which jumps from $-1/2$ to $1/2$ where $x$ crosses $x_c$. Taking `path` and `late` as one switch, $x = t$; in the band between them, $\epsilon x_c$ wide, $x' = -1$. On $[0, 2]$ with `step.dt` 1.
- Schedule: a subcycle with `group` `["cell"]`, `limits` `[{"max": M}]`, `resolution` `"none"` and `tolerance` `{"reltol": r, "abstol": 1e-8, "hold": ["Box.path", "Box.late"], "locate": ["Box.path", "Box.late"]}` over the ROS2 leaf over `Box.x` (`dt` `step`, `dense_lu`, `dt_scope` `global`).
- The location brackets the jump of `path` to the location tolerance ($r$ of the trial, D312). The run a margin past the bracket (D303) sees both switches, the event trial ends there, and the next trial starts in that regime.
- Checks, for $M \in \{0.5, 0.37, 0.23\}$ and $r \in \{10^{-3}, 10^{-4}\}$: $x(2)$ within $10^{-9}$ of 2, two located switches and two runs past them (one per cell). With $\epsilon=10^{-8}$, $r = 10^{-4}$, $M = 0.37$, $c=1$ and $x_c=(0.7, 1.4)$, the first switch stalls $x$ at $x_c$ and the later threshold, beyond the margin, stays inactive. So it does with both thresholds in one regime: `path` 0, 1 and 2, $x' = 1 - \mathrm{path}\,(2 - \mathrm{path})$, `path` alone held and located. Without monitors, from $x(0) = 1$ with $c = 1$, $M = 1$ and $r = 10^{-4}$, $x$ stops at the first threshold of a `path` that has returned to 0 where the margin sees only `late`: one that is 1 at the first iterate's end, and one that is 1 only at its midpoint (spec/methods.md §18.6: the iterate and the margin are read together).
- Located without being held: `locate` `["Box.path", "Box.late", "Box.code"]` with `hold` `["Box.path", "Box.late"]` plans, `code` (read by `path`'s definition alone) having the switching function $x - x_c$; `locate` `["Box.path", "Box.late"]` with `hold` `["Box.path"]` is `subcycle_locate_invalid` at the second entry, `late` being read by the leaf. The planner also refuses unheld `code` when a frozen tendency of the leaf reads it.

### 1.22 `kept_chord` (D310)

A solve whose Jacobian drifts slowly through a subcycle and jumps at a located switch (spec/methods.md §15.3). The toy `tests/conformance/toys/kept_chord.esm`; the run configs are written by the tests (`rust/earthsci-integrator/tests/kept_chord_runtime.rs`, `julia/EarthSciIntegrator.jl/test/kept_chord_runtime.jl`).

- Index set `cell` (2). State $x' = -kx$, $x(0) = 1$, $k = (0.1, 0.13)$; the regime $\mathrm{poor} = $ `ifelse(x < 1/2, 1, 0)`, elementwise; the algebraic $z$ with $c z = 1$, $c = (1 + x)(1 + 9\,\mathrm{poor})$; $s' = z$, $s(0) = 0$. Each cell switches once, at $t = \ln 2 / k$ (6.93 and 5.33).
- Schedule: one macro step, a subcycle over the ROS2 leaf of $x$ and $s$ and then the `newton` solve of $z$ (`converged.residual` $10^{-12}$): with `group` and `tolerance`, with `group` under limits, under limits over both cells, and with a fixed `n`.
- To $t = 4$, with `chord: "subcycle"`: the final $s$ is that with `chord: true` to $10^{-10}$, and each group forms one Jacobian (three under `tolerance`, whose first trial starts with none: its whole substep and each half form one). With `maxiter` 1 every attempt on a kept Jacobian fails, since the residual is linear and only the solve's own Jacobian solves it in one iteration; the attempt taken again succeeds, with the same $s$ and as many Jacobians as `chord: true` forms.
- To $t = 10$, `tolerance` with `locate` `["Box.poor"]`: one located switch per cell, the same $s$ to $10^{-10}$, and less than half of the Jacobians of `chord: true`.

### 1.23 `scaled_decay`

A named absolute tolerance (spec/run-config.md §4.2): one problem in two units, the second with a scale that differs between levels. The toy `tests/conformance/toys/scaled_decay.esm`; the plan cases `tests/conformance/plans/fixtures/toy_scaled_decay/`.

- Index sets `kind` (2) and `lev` (3). States $y' = e_l - k_s y^2$, $y(0) = 1$, and $x' = e_l/m_l - k_s m_l x^2$, $x(0) = 1/m_l$, over (`kind`, `lev`), with $k = (2, 300)$, $e = (1/2, 1/32, 8)$, $m = (1, 4, 1024)$: $x = y/m$ at all times. The scales are powers of two, so the scaled problem's arithmetic is the unscaled one's exactly.
- The observed `tol`$_l = a/m_l$ over `lev` alone, $a = 10^{-3}$: the absolute tolerance of $x$ that is $a$ for $y$.
- Cases, one macro step of 0.5: a `Rosenbrock23` leaf of $y$ with `abstol` $a$ and one of $x$ with `abstol` `Box.tol`, under one controller for the leaf, under one for each cell, and inside a subcycle grouped by `lev` with `limits`; and a subcycle grouped by `lev` with `tolerance` over a `ForwardEuler` leaf.
- Required: $m_l x$ equals $y$ to rounding, and $x$'s leaf or subcycle accepts and rejects exactly as many steps as $y$'s, in every group and cell. With the number $a$ for $x$, they differ.

### 1.12 `column_imex` (M4b)

Implicit columns and IMEX Euler with the per-column banded solve (D131). Fixture `toy_column_imex`.

- Index sets `x` (4, horizontal) and `lev` (6, vertical). States $A$ and $B$ over `x` × `lev`; $A$ starts at $1 + i/4 + k^2/8$ (an `ic`), $B$ at 0.25. Parameters $k_z = 40$, $v = 0.5$, $k_f = 3$, $k_b = 1.5$. Interval $[0, 1]$, macro step 0.25.
- Three operators, by locality: `vertical` (column), $A_k' \mathrel{+}= k_z (A_{k+1} - 2A_k + A_{k-1})$ with zero flux at both ends; `horizontal` (stencil), periodic upwind advection of $A$ along `x` at speed $v$; `chemistry` (pointwise), $r = k_f A - k_b B$, $A' \mathrel{-}= r$, $B' \mathrel{+}= r$.
- Invariant: $\sum (A + B)$ over every cell.
- The column leaf over `vertical` and `chemistry` has two variables, so its level-major column (operator-interface.md §4) couples $A$ and $B$ at one level beside the diagonal: $k_l = k_u = 2$.
- Cases: `rodas4` and `trbdf2` (a stencil leaf, SSPRK33, then the column leaf with `banded`), `imex` (one IMEX Euler leaf, `horizontal` explicit, the others implicit, `banded`). Checks: each case agrees with the same case run with `dense_lu` over the whole leaf to $10^{-12}$ relative (the two factor different matrices: the whole leaf in species-major order against each column in level-major order, so they agree to roundoff, not bitwise), takes the same steps, and conserves the invariant to roundoff.

### 1.12 `switch_slide`, `switch_cross`, `switch_leave` (issue #81)

Switching surfaces of `ifelse` predicates (spec/methods.md §16), on one scalar state $x$, $x(0) = 0$, over $[0, 200]$, with $a = b = 0.01$ and $x_c = 1$. Each is `.esm` only (`../tests/conformance/toys/switch_*.esm`), run by the run configs in `../tests/conformance/switching/` (TRBDF2, `reltol` 1e-8, `abstol` 1e-10, `step.dt` 50) and by the same configs with another method; both test suites check them (`julia/EarthSciIntegrator.jl/test/switching.jl`, `rust/earthsci-integrator/tests/switching.rs`).

- `switch_slide`, issue #81's reproduction: $x' = a$ where $x < x_c$, $-b$ elsewhere. Both sides point into $x = x_c$, which $x$ reaches at $t = 100$ and slides on: $x = at$ up to $t = 100$, then $x_c$. Issue #81's checks are $x(50) = 0.5$ to `rel` 1e-6 and $x(200) = 1$ to `abs` 1e-3; the suites also check $x = 1$ at $t = 100, 150, 200$ to 1e-8. A Rosenbrock leaf refuses the sliding mode (§16.5).
- `switch_cross`, the issue's control: $x' = a$ where $x < x_c$, $10a$ elsewhere; $x$ crosses once at $t = 100$: $x = x_c + 10a(t - 100)$ after it.
- `switch_leave`: $x' = a$ where $x < x_c$, $ct - b$ elsewhere, with $b = 0.015$ and $c = 10^{-4}$. $x$ reaches $x_c$ at $t = 100$, slides while the upper side's field $ct - b$ points into the surface, and leaves it upward at $t = b/c = 150$: $x = x_c + c(t - 150)^2/2$ after it, 1.125 at $t = 200$.

The cases with a sliding mode and with a crossing check every output at multiples of 5 against these exact solutions to `rel` 1e-7 (TRBDF2, Kvaerno4, Tsit5; BackwardEuler on `switch_slide` with the issue's checks only, since it accepts the first step of every invocation untested, §5.5), and the replay of each run (spec/tape.md §3) bitwise.

### 1.13 `switch_cells`, `switch_cells_elementwise`, `switch_coupled` (issue #81)

One switching surface per cell of an array (spec/methods.md §16.1), and the refusal of coupled sliding modes (§16.5). Each is `.esm` only (`../tests/conformance/toys/`), run by `../tests/conformance/switching/{cells,cells_elementwise,coupled}.TRBDF2.run.json` (as §1.12's) and by the same configs with another method, in both test suites.

- `switch_cells`: a state $x$ over index set `cell` of size 4, $x(0) = 0$, with per-cell parameters, $x_i' = a_i$ where $x_i < x_{c,i}$ and $c_i t - b_i$ elsewhere, written per cell in a `faq` (a `faq` site, four surfaces). With $a = (0.01, 0.008, 0.0125, 0.02)$, $b = (0.01, -0.1, 0.015, 0.01)$, $c = (0, 0, 10^{-4}, 0)$ and $x_c = (1, 1, 1, 3.5)$, the cells reach their surfaces at different times:
  - cell 1 slides on $x = 1$ from $t = 100$;
  - cell 2 crosses at $t = 125$: $x = 1 + 0.1(t - 125)$ after it;
  - cell 3 slides from $t = 80$ and leaves upward at $t = 150$: $x = 1 + 5 \times 10^{-5}(t - 150)^2$ after it;
  - cell 4 slides on $x = 3.5$ from $t = 175$.

  So cells 1 and 3 slide at once over $[100, 150]$, cell 2 crosses while they slide, and cell 3 leaves while cell 1 slides.
- `switch_cells_elementwise`: the same, with the switch written elementwise in an observed rate $r$ of shape `[cell]`, `r = ifelse(x < x_c, a, c t - b)`, and $x_i' = r_i$ (an elementwise site).
- `switch_coupled`: $x' = a$ where $x < 1$, $-a$ elsewhere; $y' = 2a$ where $y < x$, $-2a$ elsewhere; $a = 0.01$, $x(0) = 0.6$, $y(0) = 0$. $x$ slides on $x = 1$ from $t = 40$; at $t = 50$, $y$ reaches $x$, where both sides point into $y = x$ too, but $x$'s switch moves $y - x$: the run ends with the refusal of §16.5.

The suites check every output at multiples of 5 of every cell against these exact solutions to `rel` 1e-7 (TRBDF2, Kvaerno4, Tsit5), the replay of each run bitwise, and `switch_coupled`'s refusal.

## 2. Cases

[`../tests/conformance/m1/cases.json`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m1/cases.json) lists the cases. It is generated by [`make_cases.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m1/make_cases.py) beside it; CI checks the two agree. A case is a run config (spec/run-config.md) whose `model` is `toy:<problem>` or `toy:<problem>/<variant>`, plus what the run config does not carry: the interval (`tspan`, which the harness passes as the caller's interval, spec/run-config.md §1.1), output times, the functional for gradient cases, and the checks. The file validates against [`schemas/cases.schema.json`](/files/spec/schemas/cases.schema.json).

`model: "toy:..."` is legal only in conformance cases. Implementations accept it only from the test harness.

### 2.1 Checks

| Check | Meaning | Tier |
|---|---|---|
| `order` | Run the case at fixed `dt` for each value in `dts`. The observed order, the least-squares slope of $\log$ error against $\log$ dt for the end-state error in the max norm, is at least `expected − 0.3`. On `forced_decay` every method measures within 0.1 of its order at dts 0.1–0.0125, or above it, except ROS2 (1.71, pre-asymptotic), whose case uses dts 0.025–0.003125 (1.92). The implicit methods measure, in both implementations: BackwardEuler and IMEXEuler 0.985, TRBDF2 2.014, SDIRK2 1.913, Kvaerno3 2.966, Kvaerno4 4.588, Theta at θ = ½ 2.005. The error is against the exact solution where §1 gives one, otherwise against the `reference` result. | 2 |
| `oracle` | Run the same method in OrdinaryDiffEq with the same step sequence (`adaptive = false`, `tstops` from our tape; D31). End states agree to `rtol`. The check fails if OrdinaryDiffEq's solve does not return a successful code. OrdinaryDiffEq's SDIRK methods run with `NLNewton(κ = 1e-6)` instead of the default $\kappa = 1/100$: at the default, its Kvaerno4, which reuses $J$ across steps and takes each explicit first stage from the previous step's last one (spec/methods.md §5.1, §5.3), ends `robertson.Kvaerno4.adaptive`'s imposed step sequence with `ConvergenceFailure` ($y_3 = 0.166$ against 0.284); with $\kappa = 10^{-6}$ it agrees to $3\cdot10^{-8}$. Not reported upstream. Julia only; Rust compares with the Julia result through `cross_language`. | 2 |
| `invariant` | The problem's invariants hold at every output time to `rtol`. | 2 |
| `exact_discrete` | The end state equals §1's exact discrete solution to `rtol`. | 2 |
| `reference` | Output states agree with the `reference` result (§3) to `rtol`, relative to the largest magnitude of each state component over the run. | 2 |
| `dot_product` | spec/adjoint.md §7.1 for every step, with the frozen-tape tangent. Julia and Python; Rust has no tangent (D44). | 2 |
| `fd_gradient` | spec/adjoint.md §7.2, central differences at the listed `epsilons`. | 2 |
| `reverse_diff` | Agreement with `SciMLSensitivity.ReverseDiffAdjoint` through OrdinaryDiffEq's same method, with the tape's step sequence imposed (spec/adjoint.md §7.3), to `rtol`; on cases too large for a ReverseDiff tape, and for Kvaerno4, through which ReverseDiffAdjoint returns a zero gradient, ForwardDiff through the same solve (§7.3). Julia only. | 2 |
| `replay` | Replaying from the start with the tape reproduces every accepted step and the end state bitwise (D10). | 2 |
| `cross_language` | Julia and Rust results (§3) agree: output states and gradients to `rtol`, and accepted step counts exactly. With `rtol_steps_differ` the step sequences may differ, in count or in any step's $t$ or $h$, since a roundoff-level accept/reject flip changes every later step, and the toy problems call each platform's own `sin`, `cos` and `pow`, which may differ in the last bit (spec/adjoint.md §7.5); an adaptive controller can turn such a bit into a different step size. When they do, states and gradients agree to `rtol_steps_differ` instead, which is set from the case's `reltol` because the two then differ by about the global error. States are compared relative to the largest magnitude of each state component over the run in either result, as for `reference`; the functional relative to its magnitude; each gradient vector (`u0`, `p`) relative to its largest-magnitude entry. When the step counts agree, the tapes must also agree by path and count (spec/tape.md §5): the same records in the same order, with the same accepted counts and return codes. Run in CI by [`compare_results.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m1/compare_results.py) on the two implementations' result files. | 3 |

A check fails loudly with the measured quantity and the threshold.

## 3. Result files

For `cross_language` and for references, an implementation writes one result file per case, validated by [`schemas/result.schema.json`](/files/spec/schemas/result.schema.json):

The values in this example are illustrative:

```json
{
  "case": "robertson.Rodas4.adaptive",
  "producer": "julia",
  "t": [0, 10, 40],
  "u": [[1, 0, 0], [0.84136, 1.6e-05, 0.15862], [0.71583, 9.2e-06, 0.28416]],
  "stats": {"accepted": 63, "rejected": 2, "rhs_calls": 410},
  "functional": 0.28416,
  "gradient": {"u0": [0.1, 0.2, 0.3], "p": [-1.2, 3.4e-08, -5.6e-05]}
}
```

- `producer` is `julia`, `rust`, `python`, or `reference` (a high-accuracy OrdinaryDiffEq solve, for cases without an exact solution).
- `device_stepper` is optional and says what computed a device stepper's result ([`device.md`](/spec/device/) §14.2), as in `"device_stepper": {"device": "cpu", "configuration": "reference_order"}`. A device stepper SHOULD write it. A host stepper's result and a `reference` MUST NOT have it. Without it, the result is a host stepper's or its writer did not say.
  - `device` is the kind of device, `cpu` or `gpu`.
  - `configuration` is the configuration of the runtime's arithmetic, where the runtime offers more than one. `reference_order` always means the reference-order configuration of spec/device.md §6.3. Any other name is the runtime's own, which its documentation defines, so it is read together with `producer`. Without it, the configuration is the runtime's default.
- `t` is $t_0$ followed by the case's output times: the times of the case's `saveat` list that lie in $(t_0, t_f]$, in increasing order and each once, or $t_f$ alone when the case has no `saveat`. A listed $t_0$ is not repeated, a listed time outside $[t_0, t_f]$ is dropped, and $t_f$ is not added to a list that omits it; so `saveat` `[0, 1, 2]` with `tspan` `[0, 2]` gives `t` = `[0, 1, 2]`. `u` holds the full state at each of them, in the layout of §1. Numbers are written in shortest round-trip form.
- `functional` and `gradient` are present for gradient cases only.
- `gradient.u0` is present when `wrt` has `u0`, and `gradient.p` holds the entries of the parameters `wrt` matches, in parameter order, when there are any (spec/adjoint.md §6.1: the others are NaN, which JSON cannot hold).
- `stats.accepted` and `stats.rejected` sum over all leaves and macro steps.

Result files under `tests/conformance/m1/reference/` are checked in. They are produced by a Julia script with OrdinaryDiffEq (`Rodas5P` for stiff and `Vern9` for non-stiff problems, `reltol = abstol = 1e-13`); for `advection_reaction` the reference integrates the unsplit sum of both operators, so `order` checks measure the splitting error. The script and the files arrive with the Julia M1 implementation. Julia and Rust results are produced by CI and compared there, not checked in.

## 4. The toy problems as `.esm` documents (M2)

M2's runtimes execute plans end to end (D80). The gate replays the M1 cases on `.esm` versions of the problems: the planner plans each case, the runtime builds its operators from the plan (spec/operator-interface.md §8) and runs it, and the result must match the same implementation's run of the M1 case on the hand-written problem. Julia and Rust both run them from M2; both build their right-hand sides through the public reentrant `rhs_program` (U4, EarthSciAST 0.5.0; D53).

### 4.1 Documents

The documents are in [`../tests/conformance/toys/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/tests/conformance/toys), esm 1.3.0, each validated by EarthSciAST in conformance tier 0 (spec/plan.md §0.2). Each writes §1's equations with §1's parameter values, initial state and interval (`solver.time_span`), and evaluates to the same right-hand side up to the order of floating-point operations:

| Problem | File | Components and operators | Layout of §1 |
|---|---|---|---|
| `forced_decay` | `forced_decay.esm` | model `Decay`; operator `decay` = `{"components": "Decay"}` | `Decay.u` |
| `van_der_pol` | `van_der_pol_nonstiff.esm`, `van_der_pol_stiff.esm` (one document per variant, since a run config cannot override a parameter) | model `Oscillator`; `oscillator` | `Oscillator.y`, `Oscillator.z` |
| `robertson` | `robertson.esm` | model `Kinetics`; `kinetics` | `Kinetics.y1`, `y2`, `y3` |
| `photostationary_cells` | `photostationary_cells.esm` | model `Photo`, arrays over index set `cell` (16), $\varphi_c$ written as $(\pi/8)(i - 1)$ for 1-based $i$; `photochemistry` | `Photo.NO2`, `Photo.NO`, `Photo.O3`, species-major |
| `advection_reaction` | `advection_reaction.esm` | model `Reaction` owns $A$ and $B$ and the exchange; model `Transport` authors `D(Reaction.A)` (periodic upwind, the seam cell reading cell 64), joined by `operator_compose`; `transport` = `{"components": "Transport"}`, `reaction` = `{"components": "Reaction"}` | `Reaction.A`, `Reaction.B`, species-major |
| `source_decay_map` | `source_decay_map.esm` | model `Box`; the map is the observed `Box.u_decayed` reading `Box.dt` (eqice's form) | `Box.u` |

`source_decay_map` is planned from M4b, when `map` operators arrive (D132; fixture `toy_source_decay_map`); at M2 its document was validated and its planning was a refusal fixture (`unsupported_map_operator`).

### 4.2 Cases

[`../tests/conformance/m2/cases.json`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m2/cases.json) is generated from the M1 cases by [`make_cases.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m2/make_cases.py) beside it; CI checks the two agree. An M2 case is the M1 case, changed as follows:

- `id` is the M1 case's `id` prefixed with `m2.`, so the two suites' result files (§3) never carry the same `case`;
- `model` is the problem's document, relative to the cases file, and `operators` defines the problem's operators by the selectors of §4.1, so the M1 schedule's operator names resolve;
- every leaf's `control.dt_scope` is `global`, as at M1 (D17's `cell` default for pointwise leaves waits for M3, and at M2 an omitted `dt_scope` resolves to `global` too, D94);
- `adjoint` is removed and the only check is `toy_equivalence` (§4.3): planned operators provide no `vjp_p` or second-order calls at M2, so they support only the adjoints of spec/operator-interface.md §8.3 (with respect to the initial state), which each implementation's own tests check;
- `layout` lists the variables of §4.1's last column.

Left out: `source_decay_map` (maps), and every case with a Rosenbrock leaf on a time-dependent problem (`forced_decay`, `photostationary_cells`), since planned operators have no `ft` at M2 (spec/plan.md §10 item 4; U17 restores them), and the planner refuses such a leaf (`unsupported_time_derivative`, D94). That leaves 41 of the 51 M1 cases.

### 4.3 The `toy_equivalence` check

A runtime writes an M2 case's result file (§3) with `u` in the case's `layout`: the listed variables' cells, each variable column-major, in the listed order. That is §1's layout. The check compares this result file with the same implementation's result file for the M1 case named by `against`, by the rule of the `cross_language` check (§2.1) with the check's `rtol` and `rtol_steps_differ`: states agree to `rtol` relative to each component's largest magnitude when the step sequences agree, and to `rtol_steps_differ` when they differ, in count or in any accepted step's $t$ or $h$. Only states and step sequences are compared, not tape paths; an M1 gradient case's `functional` and `gradient` have no counterpart in its M2 run. The two runs evaluate the same equations in a different order of floating-point operations (the hand-written right-hand side against EarthSciAST's compiled one, and species order inside a `block_lu` block), so step sequences may differ in adaptive runs, as between languages.

### 4.4 Cases with data input (D87)

M2's runtimes also fetch data and run leaves that read it (spec/operator-interface.md §8.4). Three problems with no M1 counterpart gate this, each with an exact solution, so their checks are against a reference rather than `toy_equivalence`. Together they exercise everything an esm data source can declare that reseact.esm uses, and the rest of esm-spec §8: `data_decay` the two-record bracket across a file boundary (this section), `data_monthly` calendar cadence, a custom substitution and mirrors (§4.5), `data_points` a points source with codes, a record filter and a discovered extent (§4.6). Their data files are small, checked in beside each model with the generator that writes them and the reference result files; CI regenerates them and compares decoded values (not bytes, which the HDF5 library stamps) and references.

**`data_decay`** (`tests/conformance/toys/data_decay.esm`). Model `Decay`, `domain.temporal.reference_time` `2016-01-01T00:00:00Z`, index sets `x` (3) and `rec` (2):

- state `u[x]`, $u(t_0) = 1$; one operator `decay` = `{"components": "Decay"}`, pointwise;
- `Decay.F_k[rec, x]`, a data-fed parameter (`default` 1.0e-4) from source `Rate`: `kind` `grid`, `url_template` `data/data_decay/rate_{date:%Y%m%d}.nc`, `temporal` `{"start": "2016-01-01T00:00:00Z", "frequency": "PT1H", "file_period": "P1D", "records_per_file": 24, "time_variable": "time"}`, `metadata.esio_format` `"netcdf"`, `file_variable` `K`, and its `rec` axis a record axis (`"records": true`, spec/plan.md §4.1);
- `Decay.s[x]`, a data-fed parameter (`default` 1.0) from source `Scale`, a `static` source with no `temporal` (`const`), file `data/data_decay/scale.nc`, `file_variable` `S`;
- the observed weight `Decay.w` $= \mathrm{frac}(t/3600)$, and $u_i' = -s_i\,\big((1 - w)\,F_k[1, i] + w\,F_k[2, i]\big)\,u_i$.

**Data.** Two daily files, `rate_20160101.nc` and `rate_20160102.nc`, each with `K(time, x)` for the 24 hourly records of its day (CF `time` in `hours since 2016-01-01 00:00:00`), and `scale.nc` with `S(x)`. All are netCDF-4, a few kilobytes, checked in under `tests/conformance/toys/data/data_decay/` with their generator `make_data.py`, which also writes the reference result file. The values are $K_{h,i} = 10^{-4}\,(1 + i/2 + (h \bmod 5)/4)$ for hour $h$ counted from the origin and $i = 0, 1, 2$, and $S_i = 1 + i/4$. CI regenerates the files and compares their decoded values (not their bytes, which the HDF5 library stamps) and the reference.

**Exact solution.** The blend is linear in $t$ within each hour, so with $\kappa_i(t) = s_i\,k_i(t)$, $u_i(t) = \exp\!\big(-\int_{t_0}^{t} \kappa_i\big)$, the integral a sum of trapezoids $1800\,s_i\,(K_{h,i} + K_{h+1,i})$ over whole hours plus a partial one. The generator evaluates it in binary64 at each output time.

**Cases.** The interval is $[79200, 93600]$ (22:00 on 1 January to 02:00 on 2 January), so the run crosses a file boundary at midnight, and forcing epochs begin at 79200 ($t_0$), 82800, 86400, 90000 and 93600 ($t_f$, a refresh time read only by the stages at exactly $t_f$; spec/operator-interface.md §8.4.3), and the last sample needs the 03:00 record of 2 January, which `rate_20160102.nc` holds; `output.saveat` is 3600, and `step.hit` is `["forcing_refresh", "output"]` (spec/plan.md §7.3):

| id | schedule | checks |
|---|---|---|
| `m2.data_decay.tsit5` | one adaptive `Tsit5` leaf, `reltol` 1e-8, `abstol` 1e-12 | `reference` at `rtol` 1e-6; `cross_language` with `rtol_steps_differ` |
| `m2.data_decay.tsit5_dt600` | one `Tsit5` leaf, `dt` 600 | `reference` at `rtol` 1e-7; `cross_language` |

The runtimes' own tests add the check of spec/operator-interface.md §8.4.2 item 3 on this model: each buffer at $t_0$ equals EarthSciAST's `esm_problem` forcing buffer for the same providers, bit for bit. They also run a variant whose initial condition reads data, `ic(u[i]) = Decay.s[i]`, and check that the run starts from $u_i(t_0) = S_i$, the data value, not the default 1.0 (spec/operator-interface.md §8.4.5), and ends at $S_i$ times the exact solution above. In that variant the operator reads `Decay.s` too; the plan fixture `initial_state` (tests/conformance/plans/fixtures/initial_state) has start values that read data no operator reads, directly, through an observed and through a `param_to_var` coupling, and an initialization system (spec/plan.md §6.16), and both runtimes check the states they start from. An adaptive Tsit5 run also exercises the selection of spec/operator-interface.md §8.4.1: its stages with $c = 1$ land on each hourly boundary, where $w = 0$ and only the new epoch's bracket gives the right rate. A Rosenbrock case waits for time-derivative documents (U17), since `decay` depends on $t$ through $w$.

### 4.5 `data_monthly`: calendar cadence, a custom substitution and mirrors

`tests/conformance/toys/data_monthly.esm` mounts a component file `inventory.esm` (model `Inv`, with source `Inventory` and the data-fed parameter) through `{"ref": "data_monthly/inventory.esm", "url_substitutions": {"sector": "point"}}`, so the custom substitution is bound by the model at load (esm-spec §4.7, §8.2). Model `Emis`, `domain.temporal.reference_time` `2016-01-01T00:00:00Z`, index set `x` (3):

- state `c[x]`, $c(t_0) = 0$; one operator `emis`, pointwise; $c_i' = E_i$;
- `Emis.E[x]`, mapped by `param_to_var` from the data-fed `Inv.E` (which carries the `default` 1.0e-6, since the surviving parameter is the source's declaration, EarthSciAST#634), from source `Inventory`: `kind` `grid`, `url_template` `absent/inv_{sector}_{date:%Y%m}.nc` (no such directory, so the read must fail over), `mirrors` `["inv_{sector}_{date:%Y%m}.nc"]`, `temporal` `{"start": "2016-01-01T00:00:00Z", "frequency": "P1M", "file_period": "P1M", "records_per_file": 1, "time_variable": "time"}`, `metadata.esio_format` `"netcdf"`; `file_variable` `E_day`, `unit_conversion` the expression $1/86400$ (per day to per second), a `select` taking cells 2–4 of the file's 5 along its `x` dimension, one record per sample.
- **Data.** `inv_point_201601.nc`, `inv_point_201602.nc`, `inv_point_201603.nc`, each `E_day(time, x)` with one record, $E_{m,i} = 10^{-6}\,(m + i)$ for month $m$ = 1, 2, 3 and file cell $i$ = 1…5.
- **Exact solution.** $E$ is constant within each calendar month, so $c_i(t)$ is the sum over months of $E_{m,i+1}/86400$ times the seconds of the month inside $[t_0, t]$.
- **Cases.** Interval from 2016-01-20 to 2016-03-10 (`time` given as timestamps, D74), so the run crosses 1 February and 1 March 2016, a 31-day and a 29-day month, and a cadence of fixed length lands on neither; `output.saveat` 1 day; `step.hit` `["forcing_refresh", "output"]`. `m2.data_monthly.tsit5`: one adaptive `Tsit5` leaf; `reference` at `rtol` 1e-10 (the solution is piecewise linear and every month boundary is a tstop), `cross_language` with `rtol_steps_differ`.

### 4.6 `data_points`: a points source with codes, a record filter and an extent

`tests/conformance/toys/data_points.esm`. Model `Src`, index sets `x` (3) and `stn` sized by the metaparameter `N_STN` (default 4):

- state `c[x]`, $c(0) = 0$; one operator `sources`, pointwise; $c_i' = \sum_j \text{rate}_j\,[\text{cell}_j = i]$, a `faq` sum over `stn` of `ifelse` on the code (it reads no state across cells, so the operator is pointwise);
- source `Stations`: `kind` `points`, no `temporal` (`const`), `url_template` `data_points/stations.csv`, `metadata.esio_format` `"csv"`, `record_filter` `{"require_finite": ["rate"]}`, `extent` `{"metaparameter": "N_STN"}`; data-fed `Src.rate[stn]` (`file_variable` `rate`, `default` 1.0e-3) and `Src.cell[stn]` (`file_variable` `cell`, `codes` mapping the text codes `"a"`, `"b"`, `"c"` to 1, 2, 3, `default` 1.0).
- **Data.** `stations.csv`, six rows, two with a `rate` of `NaN` (not blank: EarthSciIO's CSV readers never read a blank cell as `NaN`, so a blank would make the column text), so four survive the filter and the discovered extent equals the planned `N_STN`.
- **Exact solution.** $c_i(t) = t \sum_{j:\,\text{cell}_j = i} \text{rate}_j$.
- **Cases.** Interval $[0, 3600]$, `output.saveat` 600. `m2.data_points.tsit5`: one adaptive `Tsit5` leaf; `reference` at `rtol` 1e-12, `cross_language` with `rtol_steps_differ` equal to its `rtol`, so that the states are held to the same bound when the step sequences differ, as a device stepper's do (spec/device.md §15). The runtimes' tests add a variant run with `N_STN` bound to 5 at load, which must be refused before the first step for the extent mismatch (spec/operator-interface.md §8.4.2 item 4).

The Rust CSV reader this case needs arrived with EarthSciIO's document providers (spec/plan.md §10 item 19).

## 5. reseact-shaped problems for partitioning (M3)

M3's runtime cases (spec/partitioning.md §9) run small reseact-shaped problems with each `dt_scope` and check that results do not depend on how the work is divided. They have no M1 counterpart and no exact solution: their checks are `invariance` and `scope_agreement` (spec/partitioning.md §9.3), each implementation on its own, and `cross_language`.

### 5.1 `reseact_mini`

[`../tests/conformance/toys/reseact_mini.esm`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/toys/reseact_mini.esm), esm 1.3.0, written with its data by [`make_data.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/toys/make_data.py) (CI regenerates both and compares the document's text and the data's decoded values). Model `Mini`, `domain.temporal.reference_time` `2016-01-01T00:00:00Z`, index sets `lon` (6), `lat` (4), `lev` (5) and `rec` (2, a record axis), 120 cells, 360 DOFs; `solver.time_span` $[79200, 90000]$ (22:00 on 1 January to 01:00 on 2 January 2016).

- States `NO2`, `NO`, `O3` over `[lon, lat, lev]`, defaults 10, 5 and 40.
- A data-fed parameter `TS[rec, lon, lat]` (`default` 290) from source `Met`: `kind` `grid`, `url_template` `data/reseact_mini/met_{date:%Y%m%d}.nc`, hourly records, 24 per daily file, `metadata.esio_format` `"netcdf"`, file variable `TS(time, lon, lat)` with $T_{h,i,j} = 285 + 2i + 1.5j + 3 \sin(2\pi h/24)$ for hour $h$ from the origin and 1-based $i$, $j$. The observed `w` $= t/3600 - \lfloor t/3600 \rfloor$ blends the two records, as reseact's GEOS-FP fields are blended.
- With 1-based cell indices $(i, j, k)$:
  - photolysis $J = j_0 \max\big(0, \sin(\omega t + (\pi/3)(i - 1))\big)\,(1 - 0.15(k - 1))$, $j_0 = 10^{-2}$, $\omega = 2\pi/10800$: a sun that rises and sets at a different time in each longitude and weakens with level, so cells switch between day and night stiffness at different times;
  - thermal rate $k_T = k_0 (1 + 0.01(T - 290))$, $k_0 = 4.4 \times 10^{-4}$, $T = T_1 + w (T_2 - T_1)$ the blend of `TS` at the cell's column;
  - $r = J\,\mathrm{NO_2} - k_T\,\mathrm{NO}\,\mathrm{O_3}$; chemistry $\mathrm{NO_2}' = -r$, $\mathrm{NO}' = r + e_0 \max(0, 2 - k)$ (an NO source at the surface, $e_0 = 0.002$), $\mathrm{O_3}' = r - v_d\,\mathrm{O_3}$ ($v_d = 1.5 \times 10^{-5}$): pointwise;
  - periodic first-order upwind advection along `lon`, $-(u/\Delta x)(X_{i} - X_{i-1})$ with cell 1 reading cell 6, $u = 10.5$, $\Delta x = 20000.5$: stencil;
  - a column mean along `lev`, $k_{\text{mix}}(\bar X - X_k)$, $k_{\text{mix}} = 5 \times 10^{-4}$: column.

  The three parts are summands of one equation per species, so a run config selects them by locality, as reseact.esm's own run config does: `transport` = stencil and column, `chemistry` = pointwise.

### 5.2 Cases

[`../tests/conformance/m3/cases.json`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m3/cases.json), generated by [`make_cases.py`](https://github.com/EarthSciML/EarthSciIntegrator/blob/main/tests/conformance/m3/make_cases.py). Every `reseact_mini` case runs $[79200, 90000]$ with the prototype's split: `step.dt` 300, `hit` `["forcing_refresh", "output"]`, `output.saveat` 1800; transport `SSPRK43` (`reltol` 1e-4, `abstol` 1e-6, `dt0` 15, `dt_scope` `global`), then chemistry (`reltol` 1e-4, `abstol` 1e-9, `dt0` 0.5, `domain.nonnegative` `"all"`, `on_violation` `"reject"`). The run crosses a daily file boundary at midnight and an epoch boundary every hour. Results are reported in the layout `Mini.NO2`, `Mini.NO`, `Mini.O3`.

| id | chemistry | `dt_scope`, partition | checks |
|---|---|---|---|
| `m3.reseact_mini.global` | `Rosenbrock23`, `block_lu` without pivoting | `global`, 4 shards | `invariance` (shards 1–120, lanes 1–8, threads 1–4), `cross_language` |
| `m3.reseact_mini.cell` | `Rosenbrock23` | `cell`, 4 shards, 8 lanes | `invariance`, `scope_agreement` with `m3.reseact_mini.global` at 1e-3, `cross_language` |
| `m3.reseact_mini.global_trbdf2` | `TRBDF2` | `global`, 4 shards | `invariance`, `cross_language` |
| `m3.reseact_mini.cell_trbdf2` | `TRBDF2` | `cell`, 4 shards, 8 lanes | `invariance`, `scope_agreement` with `m3.reseact_mini.global_trbdf2` at 1e-3, `cross_language` |
| `m3.reseact_mini.shard` | `TRBDF2` | `shard`, 4 shards, `reshard` every 2 | `invariance` (lanes and threads only), `scope_agreement` with `m3.reseact_mini.global_trbdf2` at 1e-3, `cross_language` |

`photostationary_cells` (§1.4, its `.esm` of §4.1) runs one `TRBDF2` leaf (`reltol` 1e-6, `abstol` 1e-9, 3 shards) on $[0, 3600]$ with `step.dt` 600 and output every 600 s, as `m3.photostationary_cells.global` and `m3.photostationary_cells.cell`; the second checks `scope_agreement` with the first at 1e-5. Its cells' photolysis is phase-shifted, so their step sequences differ under `cell`.

`cross_language` uses `rtol` 1e-9 and `rtol_steps_differ` 1e-3 throughout. The `Rosenbrock23` cases need the time-derivative document (spec/plan.md §6.7), since the chemistry depends on $t$; the `TRBDF2` cases do not.

## 6. Iterative and single-precision linear solves on a leaf

Cases that pin spec/methods.md §4.5 across runtimes. They use the M1 problems (§1) and join `m1/cases.json`, through its generator, with the first runtime that can run them. No file holds them until then. A runtime that refuses the feature skips them and names it.

**The check `linsolve_agreement`** (tier 2, each runtime on its own). The case's run config is run a second time with every precision role `f64` and another `linsolve`: `dense_lu` for the `gmres` cases, the same `block_lu` without refinement for the single-precision ones. Both runs have a fixed `dt`, so they take the same steps. The output states agree to `rtol`, relative to the largest magnitude of each state component over the run, as for `reference`. The steps are fixed because an adaptive leaf's error estimate can be a small difference of stage values, which turns differences in the last digits of a solve into other step sizes.

**GMRES.** `advection_reaction` (§1.5) as one leaf over `transport` and `reaction`: 128 unknowns, coupled along the grid and between the species, so `block_lu` cannot take it. Interval $[0, 1/2]$, `dt` 0.05, or 0.01 for `IMEXEuler`, with `reaction` explicit and `transport` implicit. The gradient is that of `advection_reaction.lie.gradient`.

| Case | Methods | `gmres` options | Checks |
|---|---|---|---|
| `gmres.ilu0` | `Rodas4`, `Rosenbrock23`, `TRBDF2`, linearized `BackwardEuler`, `IMEXEuler` converged and linearized | none given | `linsolve_agreement`, `dot_product`, `invariant` and `cross_language`, all $10^{-10}$ |
| `gmres.restarted` | `Rodas4`, `TRBDF2` | `precond` `none`, `restart` 20, `maxiter` 500 | the same |
| `gmres.loose` | `Rodas4`, `TRBDF2` | `rtol` $10^{-8}$ | `linsolve_agreement` and `dot_product`, both $10^{-6}$ |
| `gmres.missed` | `Rodas4`, `TRBDF2` | `precond` `none`, `maxiter` 3 | the run fails in its first step, with `Unstable` for `Rodas4` and `ConvergenceFailure` for `TRBDF2` |
| `gmres.fallback` | `Rodas4`, `TRBDF2` | `precond` `none`, `fallback` `bjacobi_ilu0`, `maxiter` 9 for `Rodas4` and 16 for `TRBDF2` (ILU(0) needs 9 iterations on these systems, and without a preconditioner `Rodas4`'s converge within 10) | `linsolve_agreement` $10^{-10}$; the same config without `fallback` fails, with the codes of `gmres.missed` |

Additional checks at the leaf solver boundary:

- `gmres.defaults`: for 1024 unknowns and omitted limits, check a cycle capacity of 30 and a total budget of 300. With `restart` and `maxiter` both 1024, check a single cycle of up to 1024 iterations.
- `gmres.scope`: take one fixed linearized `BackwardEuler` step of length 1 on two independent scalar cells with $u(0)=(1,1)$ and decay rates 1 and 2. With `precond` `none` and `maxiter` 1, `cell`, `shard` (both cells together) and `global` all succeed with $(1/2,1/3)$ to $10^{-12}$.
- `gmres.zero`: on the matrix of `gmres.ilu0`, a zero right-hand side and a zero transpose seed each return zero in zero iterations.
- `gmres.residual`: solve $Mx=b$ with $M=((1,2),(0,0))$ (rows), $b=(6,9)$, `precond` `none`, no `fallback`, and `restart` and `maxiter` both 2. In f64, normalizing each Krylov vector by componentwise division (spec/methods.md §15.3) can give a nonzero second rotated diagonal and $|g_3|=0$. Require a missed solve regardless of the estimate. The second component of $b-Mx$ is always 9, so the relative residual is at least $9/\sqrt{117}$, above the default tolerance.
- `gmres.transpose`: for a converged implicit stage with $W_i = \mathrm{diag}(1,2)$ in one system, $R_i=(1,1)$, `precond` `none`, `rtol` 0.5 and `maxiter` 1, the relative residual $1/\sqrt{10}$ passes the forward linear test but MUST end the reverse pass with a leaf and step error.

That an adaptive leaf rejects such a step is tested on one step attempt and not by a run: an attempt whose solve misses its tolerance is rejected and proposes $h\, q_{\min}$ (Rosenbrock) or $h/2$ (Newton).

**Single precision.** `photostationary_cells` (§1.4) with `block_lu` without pivoting, `factors: f32` and `dt` 60.

| Case | Methods | `refine` | Checks |
|---|---|---|---|
| `single.unrefined` | `Rosenbrock23`, `TRBDF2` | 0 | `linsolve_agreement` and `dot_product`, both $10^{-6}$; for `Rosenbrock23` also a difference above $10^{-12}$ from the f64 run, which a runtime that computed in f64 without saying so (spec/plan.md §7.5) would not have |
| `single.one` | `Rosenbrock23`, `TRBDF2` | 1 | `dot_product` $10^{-10}$ |
| `single.refined` | `Rosenbrock23`, `TRBDF2` | 2 | `linsolve_agreement`, `dot_product` and `invariant`, all $10^{-12}$, and `cross_language` $10^{-10}$ |

For `single.missed`, test the implicit adjoint at a converged stage with unit scaling ($h\gamma=1$), `refine` 0 and two diagonal blocks of $W_i$ in the same leaf. The first is $((1,1),(1,1+3\cdot 2^{-25}))$ (rows) with $R_i=(1,-1)$ on its rows. The second is $I_2$ with $R_i=(1024,0)$ on its rows. The first rounded block is nonsingular but its f64 residual misses the 1% limit. The second solves exactly and makes the combined relative residual pass. Require the reverse pass to end with an error naming the leaf and step.

**Refusals**, when the plan is loaded or the leaf is built, each naming the option: `refine` 2 with f64 factors; `factors: f32` with `gmres`; `gmres` with `fallback` `asm_lu`.
