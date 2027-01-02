---
title: "Discrete adjoints: the math per family"
---

**Status:** M0 draft, 2026-10-23. Normative for both implementations (D1, D8) unless a paragraph is marked *informative* or *open question*.

This chapter defines what the reverse pass computes. It covers:
- the functional;
- the tape;
- the model primitives;
- the forward step and its discrete adjoint for every v1 method family;
- the adjoint of every schedule combinator;
- how gradients accumulate;
- the identities the conformance suite checks.

Orchestration (checkpoints, replay, the revolve schedule) is in architecture §10 and D34. This chapter assumes a replayed step's stage values are available.

**The contract** (D4, decisions §1.4). Adjoints are method-level and discrete. Each family's adjoint is the exact transpose of the linearization of the step the forward pass actually computed, with the tape held fixed (§2). Every nonlinear and algebraic solve is differentiated by the implicit function theorem at its converged solution, never by differentiating its iterations. So:
- explicit and Rosenbrock adjoints are exact to roundoff;
- SDIRK, IMEX, θ-method and `solve`-node adjoints are exact up to the nonlinear-solve tolerance.

Continuous adjoints are not supported.

**Arithmetic form.** "The step the forward computes" means the arithmetic form the spec defines for each method (§4), not an algebraically equivalent rewrite. Where OrdinaryDiffEq implements a method in a particular form (Rodas's transformed form, Shu–Osher form for SSP methods, the ode23s form for `Rosenbrock23`), the spec adopts that form, so the tier-2 oracle (D31) and the forward pass agree in structure. An implementation MUST NOT run a method's forward step in one form and its adjoint in another.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $u \in \mathbb{R}^N$ | The leaf's state: the degrees of freedom (DOFs) its operators write (architecture §3.2 pass 3). Other state is read-only within the leaf. |
| $p$ | Active parameters: scalar parameters and array-valued (gridded) parameters (D5). |
| $F$ | Forcing buffers resident during a step: one bracket of provider records per field (architecture §7.5). |
| $f(u, p, t; F)$ | The leaf's right-hand side: the sum of its operators' derived RHS models. |
| $t_n,\ h_n$ | Start time and size of accepted step $n$, read from the tape. $h$ is short for $h_n$ when the step is clear. |
| $J(u) = \partial f / \partial u$ | The Jacobian at $(u, p, t; F)$. The time and forcing arguments are left implicit when they are the step's own. |
| $f_t = \partial f / \partial t$ | The time gradient. It is nonzero inside forcing brackets, because models blend records by time (architecture §10). |
| $f_p,\ f_F$ | $\partial f/\partial p$ and $\partial f/\partial F$. |
| $\bar x$ | The cotangent of $x$, i.e. $\partial \mathcal{J} / \partial x$ for the functional $\mathcal{J}$, a column vector shaped like $x$. |
| $\lambda_n$ | $\bar u_n$, the state cotangent at the start of step $n$. $\lambda_{n+1}$ is the cotangent of the step's output. |
| $\langle a, b\rangle$ | The Euclidean inner product $a^\top b$ over DOFs. It is unweighted; error weights never enter the adjoint. |
| $\mathrel{+}=$ | Accumulation into a cotangent. Order of accumulation is fixed (§6.4). |

A **step map** is $\Phi_n : (u_n, p, F) \mapsto u_{n+1}$ for fixed $(t_n, h_n)$ and fixed discrete decisions. Its **adjoint step** maps $\lambda_{n+1}$ to $(\lambda_n, \bar p \mathrel{+}= \cdot, \bar F \mathrel{+}= \cdot)$:

```math
\lambda_n = \Big(\frac{\partial \Phi_n}{\partial u_n}\Big)^{\!\top} \lambda_{n+1}, \qquad
\bar p \mathrel{+}= \Big(\frac{\partial \Phi_n}{\partial p}\Big)^{\!\top} \lambda_{n+1}, \qquad
\bar F \mathrel{+}= \Big(\frac{\partial \Phi_n}{\partial F}\Big)^{\!\top} \lambda_{n+1}.
```

Every section below derives one such map. Derivations linearize the forward equations ($d$ denotes a tangent) and then transpose.

## 2. Setting

### 2.1 The functional

The run config's `adjoint.functional` (architecture §4.2, §10) defines

```math
\mathcal{J} = \sum_{k} \varphi_k\big(u(\tau_k), p\big) + \int_{t_0}^{t_f} \psi(u, p, t)\, dt .
```

- **Point terms.** Each $\varphi_k$ is a named observed or reduction evaluated at an observation time $\tau_k$. Every $\tau_k$ is a macro-step boundary: the planner always makes observation times tstops, whether or not `step.hit` names their source (spec/run-config.md §5). Under a fixed `step.dt`, an observation time that is not a multiple of it is refused like any other such tstop (spec/run-config.md §8 rule 9). $u(\tau_k)$ is the full model state after the whole schedule for the macro step ending at $\tau_k$. In the reverse pass, on reaching $\tau_k$:

  ```math
  \lambda \mathrel{+}= \nabla_u \varphi_k\big(u(\tau_k), p\big), \qquad \bar p \mathrel{+}= \nabla_p \varphi_k .
  ```

- **The integral term is discretized as an integrated auxiliary state** (D26). The planner adds a state $q$ with $q' = \psi(u, p, t)$ and $q(t_0) = 0$, and sets $\int \psi \approx q(t_f)$. The integral is therefore the quadrature the forward method induces, and its adjoint is that method's adjoint applied to the augmented state $(u, q)$. Because nothing reads $q$, $\bar q \equiv 1$ throughout the reverse pass. Each stage's contribution reduces to the stage cotangent of $q$ times $\nabla_u \psi$ and $\nabla_p \psi$ at that stage.

- **Which leaf integrates $q$** (D39). Under splitting, $\psi$ reads state that several leaves write, and the leaf that integrates $q$ decides the quadrature. The planner attaches $q$ to the last leaf of the macro-step schedule, so $\psi$ sees the state after every process. `adjoint.functional.integrate_in` names a different leaf by node id. $q$ is integrated on every invocation of that leaf node, so under `strang` the two half-step invocations of the first child each integrate their half; per invocation $q$ is summed from zero and then added to the run total, which makes replay of $q$ bitwise.
- **$q$ is not in the error norm** (spec/methods.md §7), so asking for a gradient never changes the steps the forward run takes.
- **Increments.** With $\psi$ evaluated at each stage state and the stage's time, one step adds:
  - explicit Runge–Kutta: $\Delta q = \sum_i (h b_i)\, \psi(U_i)$;
  - transformed-form Rosenbrock, with $\psi$ linear in $u$ and independent of $t$, and $\sigma = 1/(h\gamma)$: $k_{q,i} = \big(\psi(U_i) + \sum_j (C_{ij}/h)\, k_{q,j} + \psi(k_i)\big)/\sigma$ and $\Delta q = \sum_i b_i k_{q,i}$, the method applied to $q' = \psi(u)$, whose Jacobian row is $\nabla_u\psi$ and has no $q$ column;
  - Rosenbrock23, likewise: $k_{q,1} = \psi(u_n) + h d\,\psi(k_1)$, $k_{q,2} = \big((\psi(U_2) - k_{q,1}) + h d\,(\psi(k_2) - \psi(k_1))\big) + k_{q,1}$, $\Delta q = h\, k_{q,2}$;
  - SDIRK and ESDIRK: $\Delta q = \sum_i b_i\,\big(h\,\psi(Z_i)\big)$ at the stage states $Z_i$ ($Z_1 = u_n$ for an explicit first stage), summed over ascending $i$ skipping zero $b_i$. Since $\psi$ does not read $q$, the $q$ component of stage $i$ is exactly $z_{q,i} = h\,\psi(Z_i)$, with no Newton iteration;
  - θ-method: $\Delta q = (h(1-\theta))\,\psi(u_n) + \theta\,\big(h\,\psi(u_{n+1})\big)$, the first term absent at θ = 1 and the second at θ = 0, as the state's $\tau$ and $\theta z$ (spec/methods.md §6);
  - linearized BackwardEuler (D166): the one-stage transformed Rosenbrock formula with $U_1 = u_n$, $k_1 = \Delta$, $b_1 = 1$ and $\sigma = 1/h$ gives $\Delta q = (\psi(u_n) + \psi(\Delta))/\sigma$;
  - IMEX Euler: refused at M1. Which part, $f_E$ or $f_I$, integrates $q$ is not specified (§8).
  
  A general $\psi$ under Rosenbrock methods follows later. At M1 a functional with an integral term is accepted only for a schedule that is a single leaf, and refused otherwise.

### 2.2 The tape and what is held fixed

The forward pass records the tape (architecture §10). In the reverse pass every tape entry is a **constant**:
- the accepted step sequence: $(t_n, h_n)$ per leaf per shard, or per-cell step counts and a hash under `dt_scope: cell`;
- shard compositions;
- converged `solve` unknowns $z$;
- every discrete decision: map and clip masks, `ifelse` and `max`/`min` branches taken, event and `every` firings, `recover` actions;
- forcing epochs, and the buffer-slot-to-provider-record map.

Rejected steps leave no trace in the state and contribute nothing to the adjoint. Error estimators, embedded solutions and dense output feed only the controller, so they are not differentiated.

The reverse pass therefore computes the gradient of the **frozen-tape map**

```math
\Phi_{\text{tape}} : (u_0, p, F) \mapsto \mathcal{J},
```

the composition of step maps with every tape entry fixed. The derivative of the step size with respect to the state, through the controller, is ignored (decisions §1.1). This is the standard choice, and it is what reseact's prototype gradient computed.

### 2.3 Reconciling with forward sensitivities that carry dt tangents (D36)

Julia's forward sensitivities push `Dual` numbers through the state, stages, error norm and controller. The controller therefore produces tangents of $h_n$. That differentiates a different map, the **adaptive map**, in which $h_n$ depends on the state. Its derivative differs from $\Phi_{\text{tape}}$'s by the terms $(\partial \Phi_n / \partial h_n)\, dh_n$. Where an accept/reject decision flips, it is not differentiable at all.

**Normative.** The forward-sensitivity implementation has two modes:
- **`dt_tangents = false` (frozen tape).**
  - The controller acts on the primal values only. Julia strips the partials before the error norm, which D13 keeps in f64 in any case.
  - $h_n$, $t_n$ and every discrete decision carry zero tangent.
  - This tangent is the exact linearization of $\Phi_{\text{tape}}$. **The M4 dot-product gate (adjoint against forward-sensitivity tangent) uses this mode.**
- **`dt_tangents = true` (adaptive map).** This mode keeps reseact's forward-sensitivity lane. It is validated against finite differences of the adaptive map. It is never compared with the adjoint by a dot product.

The default is `dt_tangents = false`, since it differentiates the map the adjoint does (D311). The call is Julia's `sensitivities` ([`operator-interface.md`](/spec/operator-interface/) §9).

**How `dt_tangents = true` runs.** The tape holds accepted steps only, but a step's size depends on the rejected attempts before it. So each adaptive leaf takes its step loop again in dual numbers, from the run's start and with a controller of its own, rejected attempts included.
- Every decision (accept or reject, stop step, clip, a dead band or bound of the controller) is taken on the values. The accepted steps keep the recorded values of $t_n$ and $h_n$, and the replay fails if its steps, rejections or clips are not the recorded ones.
- $h_n$ and $t_n$ carry tangents, from the first step's estimate on (methods.md §9). A stop step ends at a fixed time $t_s$, so $dh_n = -dt_n$.
- A bound or dead band that is active gives the step no tangent of its own. A zero error norm has none either.
- Macro steps, and substeps of a fixed number, do not move. A run is refused when another step size depends on the state (`step.limits` or a subcycle's `limits` that name a limit, a grouped subcycle), or when an adaptive leaf uses an implicit method other than Rosenbrock, is an index-1 DAE, or slides on a switching surface.
- An event step (methods.md §16.6) ends where the switching function $g$ of the surface it reaches is 0, so its end $\tau$ moves: $d\tau = -\,dg|_\tau / (dg/d\tau)$, both taken through the step, and $dh_n = d\tau - dt_n$. When no moving input reaches $g$ at a held $\tau$, as for a function of `t` and data that do not move, $d\tau = 0$. A crossing where $dg/d\tau$ is 0 and $dg|_\tau$ is not has no derivative and is refused. The crossing is located on the values, as the run located it, and each step keeps its mode.

**Which mode to use.** The adaptive map's derivative includes how the integration error changes as the steps move. For an input the model barely responds to, that can outweigh the response. In a 2 h reseact run the sensitivity of the final mean O3 in the lowest layer to the CH4 parameter is $6.8 \times 10^{-8}$ with fixed steps and $-2.1 \times 10^{-7}$ with moving ones. Central differences give the second for relative changes of $10^{-8}$, which keep the numbers of accepted and rejected steps, and $6.5 \times 10^{-8}$ for a change of $10^{-3}$, which does not. So `dt_tangents = false` is the mode for the model's response. `true` is for studying the adaptive solver, or a state-dependent crossing's time, which the frozen tape holds (methods.md §16.7).

Both modes are decided (D40). A `Dual` whose value type is f64 satisfies D13's "error norms are always f64" (D41), so with `dt_tangents = true` the partials flow through the norm into the controller; with `dt_tangents = false` they are stripped before it.

### 2.4 Steps never straddle discontinuities

Steps never cross a forcing-epoch boundary (architecture §7.5), so $F$ is constant on each step's half-open interval $[t_n, t_n + h)$. A stage at exactly the boundary $t_{k+1}$ that ends a step reads each parameter's limit from the left, epoch $k+1$'s buffer for a two-record parameter and epoch $k$'s for a one-record one (spec/operator-interface.md §8.4.1, D88), consistently in forward and reverse; for a model that blends two records with a weight that returns to 0 at a record time, that keeps $f$ continuous in $t$ over the closed step. Maps and event affects happen only between steps. Each step map is therefore smooth in $(u, p, F)$, apart from `ifelse`/`max`/`min` branches inside $f$. Those are differentiated branch-wise with the branch frozen (EarthSciASTDiff spec §3.2).

## 3. Primitives

All primitives evaluate at a given $(u, p, t; F)$. Each returns a vector shaped like its output's cotangent. None forms a matrix unless the leaf's `linsolve` stores one. The sources are EarthSciASTDiff band models (U7, U8, U9), and in Julia also DifferentiationInterface fallbacks (D38).

| Primitive | Definition | Source |
|---|---|---|
| `jvp_u(u; v)` | $J(u)\,v$ | first-order bands; Julia fallback `AutoForwardDiff` pushforward |
| `vjp_u(u; v)` | $J(u)^\top v$ | where no step of the operator forms its Jacobian (§4.1, the explicit part of §4.4, $\theta = 0$ in §4.5), the operator's state product document (spec/plan.md §6.6); elsewhere transposed bands; dedicated VJP model for recurrences and scans (U9); Julia fallback `AutoEnzyme` pullback |
| `vjp_p(u; v)` | $f_p(u)^\top v$, including array parameters | parameter bands (U7) |
| `vjp_F(u; v)` | $f_F(u)^\top v$, over buffer cells including the record axis | forcing bands (U7) |
| `solve_W(v)`, `solve_Wt(v)` | $W^{-1} v$, $W^{-\top} v$ for the leaf's $W$ (§4) | the leaf's `linsolve`. Rosenbrock reuses the forward factorization, whose $W$ is formed at $u_n$. SDIRK, IMEX Euler and the θ-method solve the exact system at the converged stage, refactoring or iterating with the forward factorization as a preconditioner (§4.3, D42; architecture §6.1) |
| `hess_u(u; {μ_i, w_i})` | $\nabla_u \sum_i \mu_i^\top J(u)\, w_i$ | second-order bands `[states, states]`, one contraction per call (U8) |
| `hess_p`, `hess_F` | $\nabla_p$ and $\nabla_F$ of the same sum | second-order bands `[states, parameters]`, `[states, forcing]` (U8) |
| `ft(u)` | $f_t(u)$ | time bands |
| `ft_vjp_u(u; ν)`, `ft_vjp_p`, `ft_vjp_F` | $\nabla_u (\nu^\top f_t(u))$, and likewise for $p$ and $F$ | second-order bands `[time, ·]` (U8) |
| `map_vjp(u; v)` | $(\partial M/\partial u)^\top v$ and $(\partial M/\partial p)^\top v$ for a step map $M$ | map band models (U6, U7) |
| `res_vjp(u, z; μ)` | $g_u^\top \mu$, $g_z^\top \mu$, $g_p^\top \mu$ for an algebraic residual $g$ | residual band models (U6) |

- `hess_*` and `ft_vjp_*` are needed only by the Rosenbrock family (§4.2).
- Explicit, SDIRK, IMEX and θ-method adjoints need only first-order primitives and transposed solves.
- Where a leaf's second-order bands are unavailable, the planner refuses a Rosenbrock adjoint on that leaf and offers SDIRK in adjoint mode (U8 decision 6).

## 4. Method families

Each subsection gives the forward step in its normative form, its linearization, and the adjoint step. Coefficients are never re-derived here. They are the shared tables in [`tableaus/`](https://github.com/EarthSciML/EarthSciIntegrator/tree/main/spec/tableaus) (D54), taken with citation from OrdinaryDiffEq's packages (D31; spec/methods.md §1). The one deliberate departure is the Kvaerno3/4 stage times (spec/methods.md §5.4):
- `OrdinaryDiffEqSSPRK`, `OrdinaryDiffEqLowOrderRK` and `OrdinaryDiffEqTsit5` for explicit methods;
- `OrdinaryDiffEqRosenbrockTableaus` and `OrdinaryDiffEqRosenbrock`;
- `OrdinaryDiffEqSDIRK`.

### 4.1 Explicit Runge–Kutta

**Butcher form** (Tsit5, BS3, RK4, Heun, Euler, and `WRF_RK3` as a plain explicit method). An $s$-stage tableau $(a_{ij}, b_i, c_i)$ with $a_{ij} = 0$ for $j \ge i$:

```math
U_i = u_n + h \sum_{j<i} a_{ij} K_j, \qquad K_i = f(U_i, p, t_n + c_i h; F), \qquad
u_{n+1} = u_n + h \sum_i b_i K_i .
```

`WRF_RK3` (Wicker–Skamarock) is the instance $a_{21} = 1/3$, $a_{32} = 1/2$, $b = (0, 0, 1)$, $c = (0, 1/3, 1/2)$. Its split-explicit use is §5.9.

*Linearization.* $dU_i = du_n + h\sum_{j<i} a_{ij}\, dK_j$, $\ dK_i = J(U_i)\, dU_i + f_p(U_i)\, dp + f_F(U_i)\, dF$, and $du_{n+1} = du_n + h \sum_i b_i\, dK_i$.

*Adjoint.* Let $\kappa_i$ be the cotangent of $K_i$ and $\sigma_i$ that of $U_i$. Sweep $i = s, \dots, 1$:

```math
\kappa_i = h\Big(b_i\, \lambda_{n+1} + \sum_{j>i} a_{ji}\, \sigma_j\Big), \qquad
\sigma_i = J(U_i)^\top \kappa_i ,
```

then

```math
\lambda_n = \lambda_{n+1} + \sum_i \sigma_i, \qquad
\bar p \mathrel{+}= \sum_i f_p(U_i)^\top \kappa_i, \qquad
\bar F \mathrel{+}= \sum_i f_F(U_i)^\top \kappa_i .
```

That is one `vjp_u` per stage with $\kappa_i \ne 0$, plus one `vjp_p` and one `vjp_F` per stage when those gradients are requested. A stage with $\kappa_i = 0$ is skipped. This happens when $b_i = 0$ and no later stage reads $K_i$, which is Tsit5's seventh stage, used only by the error estimate.

**Shu–Osher form** (SSPRK33, SSPRK43, SSPRK104, as OrdinaryDiffEqSSPRK implements them). With $u^{(0)} = u_n$:

```math
u^{(i)} = \sum_{j<i} \big(\alpha_{ij}\, u^{(j)} + h\,\beta_{ij}\, f(u^{(j)}, p, t_n + c_j h; F)\big), \quad i = 1..s, \qquad u_{n+1} = u^{(s)} .
```

The exact $(\alpha, \beta)$ arrays, including SSPRK43's embedded pair, are transcribed from `OrdinaryDiffEqSSPRK`'s `perform_step!` bodies, which state them inline rather than in tableau structs (spec/tableaus/, with file and line citations).

*Adjoint.* Seed $\bar u^{(s)} = \lambda_{n+1}$ and $\bar u^{(j)} = 0$ for $j < s$. For $i = s, \dots, 1$, and for each $j < i$ with $(\alpha_{ij}, \beta_{ij}) \ne (0, 0)$:

```math
\bar u^{(j)} \mathrel{+}= \alpha_{ij}\, \bar u^{(i)} + h\beta_{ij}\, J(u^{(j)})^\top \bar u^{(i)}, \qquad
\bar p \mathrel{+}= h\beta_{ij}\, f_p(u^{(j)})^\top \bar u^{(i)} , \qquad
\bar F \mathrel{+}= h\beta_{ij}\, f_F(u^{(j)})^\top \bar u^{(i)} ,
```

and $\lambda_n = \bar u^{(0)}$. When several $i$ share a $j$, an implementation SHOULD first form $v_j = \sum_i \beta_{ij} \bar u^{(i)}$ and then call `vjp_u` once on $v_j$. That calls `vjp_u` once per stage, as in the Butcher form. The summation order over $i$ is ascending (§6.4).

**First same as last.** For methods where the first stage of step $n+1$ reuses $f(u_{n+1})$ from step $n$ (Tsit5, BS3):
- In the adjoint, the reused value is treated as a fresh evaluation at $u_{n+1}$ belonging to step $n+1$. Its cotangent flows through $J(u_{n+1})^\top$ into $\lambda_{n+1}$ during step $n+1$'s adjoint, which is the correct chain rule.
- Step $n$'s last stage, when it serves only the next step and the error estimate, has $\kappa_s = 0$.
- Forward rule: a leaf MUST invalidate its stored stage at entry to each of its invocations within the schedule, because maps and other leaves may have changed $u$ in between.

### 4.2 Rosenbrock

v1 leaves form $J$ and $f_t$ at $(u_n, p, t_n; F)$ every step (U8). The mass matrix is the identity; the index-1 DAE case is §5.10.

**Generic form** (Rodas3, Rodas4, Rodas5P, ROS2, ROS3P, and KPP's Ros/Rodas for parity). This is OrdinaryDiffEq's transformed form with tableau $(A, C, \gamma, c, d, b)$ from `OrdinaryDiffEqRosenbrockTableaus` (`RodasTableau`):

```math
\hat W = \tfrac{1}{h\gamma} I - J(u_n), \qquad U_1 = u_n, \qquad U_i = u_n + \sum_{j<i} A_{ij}\, k_j ,
```
```math
\hat W k_i = r_i, \qquad r_i = f(U_i, p, t_n + c_i h; F) + h\, d_i\, f_t(u_n) + \sum_{j<i} \tfrac{C_{ij}}{h}\, k_j, \qquad
u_{n+1} = u_n + \sum_i b_i k_i .
```

This is the arithmetic of `OrdinaryDiffEqRosenbrock`'s generic `perform_step!` (summation order and grouping in spec/methods.md §4.1). That code stores $W = J - I/(h\gamma)$ and negates the solve, which is $\hat W$ with the sign moved. The optimization that skips an $f$ evaluation when two stages share $(A_{i\cdot}, c_i)$ does not change the math.

*Linearization.* Since $d\hat W = -dJ$, differentiating $\hat W k_i = r_i$ gives

```math
\hat W\, dk_i = dr_i + dJ(u_n)[du_n]\; k_i ,
```

where $dJ(u_n)[du_n] = \partial_u (J(u) k_i)\,du_n$, and

```math
dr_i = J(U_i)\, dU_i + f_p(U_i)\,dp + f_F(U_i)\,dF + h d_i\, df_t + \sum_{j<i} \tfrac{C_{ij}}{h}\, dk_j .
```

*Adjoint.* Seed $\bar k_i = b_i \lambda_{n+1}$. Sweep $i = s, \dots, 1$. When stage $i$ is reached, every later stage has already added into $\bar k_i$, so:

1. $\mu_i = \hat W^{-\top} \bar k_i$ (`solve_Wt`). $\mu_i$ is the cotangent of $r_i$.
2. $\sigma_i = J(U_i)^\top \mu_i$ (`vjp_u` at the stage point).
3. For each $j < i$: $\bar k_j \mathrel{+}= A_{ij}\, \sigma_i + \tfrac{C_{ij}}{h}\, \mu_i$.

Then

```math
\lambda_n = \lambda_{n+1} + \sum_i \sigma_i
\;+\; \underbrace{\nabla_u \sum_i \mu_i^\top J(u)\, k_i \,\Big|_{u_n}}_{\texttt{hess\_u}}
\;+\; \underbrace{\nabla_u \big(\nu^\top f_t(u)\big)\Big|_{u_n}}_{\texttt{ft\_vjp\_u}},
\qquad \nu = h \sum_i d_i\, \mu_i ,
```
```math
\bar p \mathrel{+}= \sum_i f_p(U_i)^\top \mu_i + \nabla_p \sum_i \mu_i^\top J k_i + \nabla_p(\nu^\top f_t), \qquad
\bar F \mathrel{+}= \text{the same with } \nabla_F .
```

The second-order term is a single `hess_u` call per step with the pairs $(\mu_i, w_i = k_i)$ (U8's contraction kernel). The $f_t$ term exists only for methods with some $d_i \ne 0$, and only where $f_t \ne 0$, i.e. inside forcing brackets or for explicitly time-dependent models.

**`Rosenbrock23`** (ode23s; Shampine–Reichelt). `OrdinaryDiffEqRosenbrock` gives it its own `perform_step!`, and the spec adopts that form. With $d = 1/(2+\sqrt 2)$ from `Rosenbrock23Tableau`:

```math
\hat W = I - h d\, J(u_n), \qquad
\hat W k_1 = f(u_n) + h d\, f_t(u_n), \qquad
U_2 = u_n + \tfrac{h}{2} k_1,
```
```math
\hat W (k_2 - k_1) = f(U_2, t_n + \tfrac h2) - k_1, \qquad
u_{n+1} = u_n + h\, k_2 .
```

The third stage and $c_{32}$ feed only the error estimate and are not differentiated.

*Adjoint.* Here $d\hat W = -hd\, dJ$.

```math
\bar k_2 = h \lambda_{n+1}, \qquad \mu_2 = \hat W^{-\top} \bar k_2, \qquad \sigma_2 = J(U_2)^\top \mu_2,
```
```math
\bar k_1 = \bar k_2 - \mu_2 + \tfrac h2\, \sigma_2, \qquad \mu_1 = \hat W^{-\top} \bar k_1, \qquad \sigma_1 = J(u_n)^\top \mu_1,
```
```math
\lambda_n = \lambda_{n+1} + \sigma_1 + \sigma_2
+ \nabla_u\big[h d\,\big(\mu_1^\top J(u)\,k_1 + \mu_2^\top J(u)\,(k_2 - k_1)\big)\big]_{u_n}
+ \nabla_u\big[h d\, \mu_1^\top f_t(u)\big]_{u_n},
```

with $\bar p$ and $\bar F$ as in the generic form: $f_p(u_n)^\top\mu_1 + f_p(U_2)^\top\mu_2$ plus the mixed second-order and $f_t$ terms. So `hess_u` is called once with the pairs $(\mu_1, hd\,k_1)$ and $(\mu_2, hd\,(k_2-k_1))$.

*Informative.* U08 writes the step in the untransformed Hairer–Wanner form, where the second-order vectors are $w_i = h(\gamma k_i + s_i)$. The primitive is the same contraction; only the vectors differ with the form.

**W-methods and inexact $W$.** The derivation above assumes the $J$ in $\hat W$ is $J(u_n)$, evaluated exactly, and exact solves. Three cases differ:
- **Low-precision storage** (architecture §8). $W$ or its factors are stored in f16, bf16 or f32, and each solve makes a fixed number of iterative-refinement sweeps (spec/methods.md §4.5). The adjoint differentiates the exact linear system $\hat W k = r$, not the sweeps. It solves $\hat W^\top$ with the same stored factors and the same number of sweeps, which apart from rounding is the transpose of the forward solve. The gradient is then consistent to the error the sweeps leave, not to roundoff (§7.1).
- **An iterative solve** (`gmres`, spec/methods.md §4.5). The adjoint differentiates the exact linear system here too: Krylov iterations, restarts and the choice of a fallback are not differentiated and not recorded on the tape. It solves $\hat W^\top \mu = \bar k$ by the same GMRES on the transposed rows with the transposed preconditioner $P^{-\top}$, applied on the right, and with the leaf's `rtol`, `restart`, `maxiter` and `fallback`. The gradient is consistent to `rtol` (§7.1). A transposed solve that misses its tolerance ends the reverse pass with an error naming the leaf and the step, since the accepted step cannot be rejected any more.
- **A lagged Jacobian** $J(u_m)$, $m < n$, reused across steps. The second-order term belongs to step $m$'s adjoint, and the tape must record where each $J$ was formed. v1 does not lag Jacobians in Rosenbrock leaves, so this is reserved.

Classical Rosenbrock methods (Rodas) lose order with an inexact $J$. The planner refuses a low-precision $W$ with them unless overridden (architecture §8).

### 4.3 SDIRK and ESDIRK

BackwardEuler, TRBDF2, SDIRK2, Kvaerno3/4, with tableau $(a_{ij}, b_i, c_i)$ from `OrdinaryDiffEqSDIRK`. Here $a_{ij} = 0$ for $j > i$ and $a_{ii} = \gamma$ for every implicit stage. For ESDIRK, $a_{11} = 0$, so $Z_1 = u_n$ explicitly.

**Forward.** For each implicit stage $i$, Newton (or Newton–Krylov) converges $Z_i$ to

```math
G_i(Z_i) \equiv Z_i - h\gamma\, f(Z_i, p, t_n + c_i h; F) - \Big(u_n + h \sum_{j<i} a_{ij} K_j\Big) = 0, \qquad K_i = f(Z_i),
```
```math
u_{n+1} = u_n + h\sum_i b_i K_i .
```

The forward pass computes $u_{n+1}$ this way also for stiffly accurate methods ($b_i = a_{si}$), where OrdinaryDiffEq takes $u_{n+1} = Z_s$ (spec/methods.md §5.1).

OrdinaryDiffEq iterates on $z_i = h K_i$ rather than on $Z_i$, and so does the forward pass (spec/methods.md §5.1–§5.2). At the exact solution the two are the same map, so the derivative below holds for either.

**Implicit function theorem.** The adjoint differentiates the map defined by the *exact* stage solutions at the computed $Z_i$. Newton iterates, the Newton matrix (which may hold a stale or low-precision $J$), line searches and convergence tests are not differentiated. With $W_i = I - h\gamma J(Z_i)$:

```math
W_i\, dZ_i = du_n + h\sum_{j<i} a_{ij}\, dK_j + h\gamma\,\big(f_p(Z_i)dp + f_F(Z_i)dF\big), \qquad dK_i = J(Z_i)dZ_i + f_p(Z_i)dp + f_F(Z_i)dF .
```

**Adjoint.** Let $\omega_i$ be the cotangent of $K_i$. Sweep $i = s, \dots, 1$:

```math
W_i^\top\, \omega_i = h\Big(b_i\, \lambda_{n+1} + \sum_{j>i} a_{ji}\, \sigma_j\Big), \qquad \sigma_i = J(Z_i)^\top \omega_i ,
```

then

```math
\lambda_n = \lambda_{n+1} + \sum_i \sigma_i, \qquad
\bar p \mathrel{+}= \sum_i f_p(Z_i)^\top \omega_i, \qquad \bar F \mathrel{+}= \sum_i f_F(Z_i)^\top \omega_i .
```

*Derivation.* Write $J_i = J(Z_i)$ and let $\rho_i$ be the cotangent of the right-hand side of the linearized stage equation, so $dZ_i = W_i^{-1}(\cdot)$. Let $\bar K_i = h(b_i\lambda_{n+1} + \sum_{j>i} a_{ji}\rho_j)$ be the cotangent that reaches $K_i$ from the output and from later stages. Then $\rho_i = W_i^{-\top} J_i^\top \bar K_i$. $W_i$ is a polynomial in $J_i$, so the two commute, and $\rho_i = J_i^\top \omega_i$ with $W_i^\top \omega_i = \bar K_i$. That gives $\sigma_i = \rho_i$, the system above, and $\lambda_n = \lambda_{n+1} + \sum_i \rho_i$, because $du_n$ enters every stage's right-hand side and the output. For the parameters, $dK_i$ receives $f_p\,dp$ directly and $J_i W_i^{-1} h\gamma f_p\,dp$ through $Z_i$. So the cotangent is $(\bar K_i + h\gamma J_i^\top\omega_i)^\top f_p = (W_i^\top\omega_i + h\gamma J_i^\top\omega_i)^\top f_p = \omega_i^\top f_p$. $\omega_i$ is the total cotangent of $K_i$, its own implicit dependence included.

For an explicit first stage ($a_{11} = 0$), $W_1 = I$ and the solve is a copy. The stiffly accurate update $u_{n+1} = Z_s$ is the same function of $(u_n, p, F)$ as $u_n + h\sum_i a_{si}K_i$ when stages are exact, so the same adjoint applies with $b_i = a_{si}$.

**Which $W^\top$.** The system matrix is $I - h\gamma J(Z_i)^\top$ at the *converged* stage. It differs from the forward Newton matrix whenever that matrix's $J$ was formed elsewhere (at $u_n$, or reused). The adjoint MUST solve the exact system, at least as tightly as forward Newton. For `gmres` and `factors: f32`, this means a relative 2-norm residual limit of $\kappa = 1/100$ (spec/methods.md §5.2 step 5) on the transposed system. We use Newton's convergence threshold because its weighted correction test does not apply to a cotangent. Two routes are allowed:
- **Refactor.** Form $J(Z_i)$ from bands and factor $W_i$. This is the default for `block_lu`, `sparse_block_lu` and `banded`, where a factorization is cheap per cell or per column. With `factors: f32` the converged stage's $W_i$ is factored in f32 and refined as the forward matrix is (spec/methods.md §4.5); such a leaf SHOULD have `refine` 1 or more in a run with an adjoint, since unrefined solves can miss the limit. After exactly the configured sweeps (including zero), check $\lVert R_i - W_i^\top \omega_i\rVert_2 \le \kappa \lVert R_i\rVert_2$ in f64, for each diagonal block of $W_i$ separately, with the norms over that block's rows. A failed check ends the reverse pass with an error naming the leaf and step, without extra sweeps.
- **Iterate.** Use the forward factorization as a preconditioner for a Krylov solve or iterative refinement on $W_i^\top$, with `vjp_u` supplying $J(Z_i)^\top v$. This is the default for `krylov` leaves. For `gmres` the options are the forward solve's (§4.2 above, spec/methods.md §4.5), with $\eta = \min(\mathrm{rtol}, \kappa)$ for the transposed solve and its fallback. The preconditioner changes the iterations and not the solution, so a runtime MAY factor it from $W_i$ instead, which it has assembled.

These defaults are decided (D42). Under refactoring each transposed solve is computed as $\omega_i = M_i^{-\top}(R_i \cdot \sigma)$, with $R_i$ the right-hand side above, $\sigma = 1/(h\gamma)$ and $M_i = \sigma I - J(Z_i, t_n + c_i h)$ factored at the converged stage as spec/methods.md §5.3 factors the forward $M$; the forward Newton solve is scaled the same way (spec/methods.md §5.2). §4.4 and §4.5 solve $W^\top \omega = \lambda_{n+1}$ likewise, as $M^{-\top}(\lambda_{n+1} \cdot \sigma)$ with $M = \sigma I - J_{(I)}(u_{n+1}, t_n + h)$ and $\gamma$ = 1 or θ.

Reusing the forward factorization is exact for Rosenbrock only; for SDIRK it is at most a preconditioner (architecture §6.1). The same holds for the $W$ of IMEX Euler (§4.4) and the θ-method (§4.5), which is formed at the converged $u_{n+1}$. *Informative:* the cost of refactoring per stage at 3-D column scale has not been measured.

### 4.4 IMEX Euler

PISM's "explicit horizontal at old time" (architecture §5). The leaf's operators split into $f = f_E + f_I$ by the run config's `imex`:

```math
u_{n+1} = u_n + h\, f_E(u_n) + h\, f_I(u_{n+1}),
```

with the implicit equation converged by Newton, which takes one linear solve to roundoff when $f_I$ is linear in $u$, as eqice's column diffusion is. With $W = I - hJ_I(u_{n+1})$:

```math
W^\top \omega = \lambda_{n+1}, \qquad
\lambda_n = \omega + h\, J_E(u_n)^\top \omega, \qquad
\bar p \mathrel{+}= h f_{E,p}(u_n)^\top \omega + h f_{I,p}(u_{n+1})^\top \omega ,
```

and $\bar F$ likewise.

The implicit part is solved to convergence by default (D43). The leaf option `implicit_solve: "linearized"` instead takes a single linearized (Rosenbrock–Euler) step: $W$ is formed at $u_n$ and the step is a one-stage Rosenbrock method, whose adjoint is §4.2 with one stage, including `hess_u`. The two coincide only when $f_I$ is linear in $u$ and independent of $t$: the linearized step evaluates $f_I$ at $(u_n, t_n)$, the converged step at $(u_{n+1}, t_n + h)$, so for $f_I = -k u + c(t)$ they differ by $h(I - hJ)^{-1}(c(t_n + h) - c(t_n))$. The leaf runs the `implicit_solve` it asks for in every case; neither the planner nor an implementation substitutes one for the other.

### 4.5 Legacy fixed steps: θ-method, forward Euler, backward Euler

```math
u_{n+1} = u_n + h\big[(1-\theta) f(u_n) + \theta f(u_{n+1})\big].
```

Forward Euler is $\theta = 0$ and backward Euler is $\theta = 1$. For $\theta > 0$, with $W = I - h\theta J(u_{n+1})$:

```math
W^\top \omega = \lambda_{n+1}, \qquad
\lambda_n = \omega + h(1-\theta) J(u_n)^\top \omega, \qquad
\bar p \mathrel{+}= h(1-\theta) f_p(u_n)^\top\omega + h\theta f_p(u_{n+1})^\top \omega .
```

For $\theta = 0$, $\omega = \lambda_{n+1}$ and no solve is needed.

Legacy WRF and PISM increments are forward Euler with `dt: "step"` and a bound dt (§5.8). Their adjoint is one `vjp_u` and one `vjp_p` of the model's own $(x_{\text{out}} - x_{\text{in}})/\Delta t$ tendency.

### 4.6 `solve` nodes: the implicit function theorem (D3a)

A `solve` node finds algebraic unknowns $z$ with
- the slow state $u$ and the parameters frozen;
- warm start, `recover` ladder and convergence criterion as configured (architecture §6.3).

$z$ is stored on the tape. Downstream nodes read $z$. In the reverse pass a cotangent $\bar z$ arrives from them, and:

```math
g_z(u, z, p)^\top\, \mu = \bar z, \qquad
\bar u \mathrel{-}= g_u^\top \mu, \qquad \bar p \mathrel{-}= g_p^\top \mu, \qquad \bar F \mathrel{-}= g_F^\top \mu ,
```

from $dz = -g_z^{-1}(g_u\,du + g_p\,dp + g_F\,dF)$. That is one transposed solve per node invocation (architecture §6.3), with `res_vjp` supplying the products. Julia MAY implement it with `SciMLSensitivity.SteadyStateAdjoint` (D32).

Three consequences of differentiating at the converged solution:
- **The warm start is not differentiated.** The converged $z$ does not depend on it, to tolerance.
- **Picard needs the unfrozen Jacobian.** A Picard iteration (D25) uses a frozen-observed Jacobian as its *iteration operator*. Its converged $z$ still solves the full residual $g(u, z, p) = 0$. So the adjoint's $g_z$ is the **unfrozen** Jacobian, including the dependence of the frozen observed on $z$ (PISM's $\nu H$ on the velocity). The planner MUST therefore emit both band models for a `solve` node with `picard.freeze`, the only place freezing is written (D51): the frozen one (`frozen_jacobian`) for the forward pass and the full one (`jacobian`) for the adjoint (spec/plan.md §1, architecture §3.4).
- **`recover` actions are tape decisions.** An under-relaxation or a revert changes only the path, not the converged $z$, and has no effect on the adjoint. A `scale_param` action changes the residual itself, $g(u, z, s\cdot p_k)$ with the recorded scale $s$. The adjoint uses the scaled residual, and the chain rule multiplies $\bar p_k$ by $s$.

**Bounded solves differentiate on the active set** (spec/run-config.md §4.10, D95). The converged $z$ of a `solve` with a bounded unknown (a model variable with `lb` or `ub`) does not zero every component of $g$, so the rule above holds on the free components only. The tape records the components at a bound, the active set $A$, and the degenerate ones among them (spec/tape.md §2); the rest are the inactive set $I$. Locally $z_A$ equals its bound $b_A(u, p)$, a number or a referenced variable, parameter or observed, and $z_I$ solves $g_I(u, z_I, z_A, p) = 0$:

```math
dz_A = db_A, \qquad g_{I,z_I}\, dz_I = -\big(g_{I,u}\,du + g_{I,z_A}\,dz_A + g_{I,p}\,dp + g_{I,F}\,dF\big).
```

In the reverse pass, with $\bar z = (\bar z_I, \bar z_A)$:

```math
g_{I,z_I}^\top \mu_I = \bar z_I, \qquad
\bar b_A = \bar z_A - g_{I,z_A}^\top \mu_I, \qquad
\bar u \mathrel{-}= g_{I,u}^\top \mu_I, \qquad \bar p \mathrel{-}= g_{I,p}^\top \mu_I, \qquad \bar F \mathrel{-}= g_{I,F}^\top \mu_I ,
```

and $\bar b_A$ goes to $\bar u$ and $\bar p$ through the VJP of a referenced bound; a number's is zero. So it is one transposed solve on the inactive block, plus the bound's VJP when a bound is a reference. With $A$ empty this is the unbounded rule. A degenerate component is in $A$, which gives the one-sided derivative that keeps it at the bound.

**The products and the solve** (D127). A runtime forms the rule above from the operator's documents:
- $g_z$ and $g_u$ are the residual's Jacobian document (spec/plan.md §6.4), unfrozen under `picard` as said above. The residual rows are paired with the unknowns (D120), so $g_z$ is square.
- One transposed solve gives $\mu_I$ and $\bar b_A$ together: with $K$ the matrix $g_z$ whose rows in $A$ are replaced by the identity's, $K^\top \nu = \bar z$ gives $\nu_I = \mu_I$ (solving $g_{I,z_I}^\top \mu_I = \bar z_I$) and $\nu_A = \bar z_A - g_{I,z_A}^\top \mu_I = \bar b_A$. It is factored one block per cell where the plan gives the operator's structure a `block` (spec/plan.md §5.4), else as one block.
- $g_u^\top \mu$ is the residual's Jacobian document applied transposed, with $\mu$ zero on the rows in $A$, read on the model state outside the unknowns.
- $g_p^\top \mu$ is the operator's `vjp` document (spec/plan.md §6.6): EarthSciASTDiff's product on the parameters axis of the residual document, evaluated with its cotangent inputs set to $\mu$ on the unknowns' rows.
- $\bar b_A$ goes to $\bar p$ by the bound's source. A bound was evaluated at the recorded scaled parameters $s\cdot p$ (spec/methods.md §15.7), so its contribution to $\bar p_k$ is multiplied by $s_k$, as the residual's is. A parameter bound adds $\bar b_{A,i}$ to that parameter's cotangent, element by element. A number, or an array parameter read only through its `default`, adds nothing. An observed bound (D125; with `adjoint` the planner admits only a state-free one, so the bound sends nothing to $\bar u$, D171) goes through the operator's `frozen_vjp` document (spec/plan.md §6.6), the parameter product of its frozen residual document, evaluated with the cotangent input of that observed's frozen state set to $\bar b_A$ at the elements in $A$ and zero elsewhere.
- $\bar F$ (data-fed parameters) would need the forcing axis's product of the residual document, which no plan emits yet: a `forcing:` entry that matches a parameter the residual reads is refused (§6.3, D286).

**A scale gets no cotangent** (D125, D127). The converged $z$ does not depend on the method's `scale`, so a parameter or observed that a scale references gets nothing from the node. Only bounds carry a derivative.

**The frozen-tape replay of a `solve` node** (§7.2, D127). The replay is the tape's map, so a `solve` node keeps its recorded decisions:
- On the replay that recomputes the forward pass for the reverse pass, the node's $z$ is the tape's converged $z$, bit for bit.
- On a replay at perturbed inputs (finite differences, §7.2), the node holds the tape's active set: $z_A = b_A$ at the perturbed inputs, and $g_I(u, z_I, z_A, p) = 0$ is solved for $z_I$ by Newton on the free rows from the tape's $z$, converged to roundoff. It does not re-solve the complementarity problem, whose active set could change. This is the map whose derivative the rule above is, the one-sided derivative at a degenerate component included.
- A tangent through the node (Julia's forward sensitivities, §7.1) is the implicit-function tangent at the node's $z$: $dz_A = db_A$, $g_{I,z_I}\, dz_I = -\big(g_{I,u}\,du + g_{I,z_A}\,dz_A + g_{I,p}\,dp\big)$. It is not the derivative of the iteration, so the solve's tolerance does not enter the dot-product identity.
- The warm start, the iterations, the `recover` path and the method (`inexact` included) are not part of the map.

## 5. Combinators

The adjoint of a composition is the composition of the adjoints in reverse order (decisions §1.1). Every combinator below states its forward map on $[t, t+\Delta]$ (architecture §4.3) and its reverse.

### 5.1 `leaf` with adaptive substeps

A leaf over $[t, t+\Delta]$ is the composition of its accepted steps $\Phi_{N-1} \circ \dots \circ \Phi_0$, read from the tape. Its adjoint applies the family's adjoint step for $n = N-1, \dots, 0$ to stage values from the replay (architecture §10). Under `dt_scope: shard` or `cell`, each shard or cell has its own step sequence. Pointwise leaves have no coupling between cells, so the per-cell reverse sweeps are independent and may run in any order. Their contributions to $\bar p$ are reduced in the fixed order of §6.4.

### 5.2 `sequence`

$\Phi = \Phi_m \circ \dots \circ \Phi_1$, so the reverse runs $\Phi_1^*, \dots$ in the order $m, \dots, 1$.

### 5.3 `strang`

The forward is $a(\Delta/2)\, b(\Delta)\, a(\Delta/2)$, generalized symmetrically for $n$ children. The reverse runs the second $a$ half, then $b$, then the first $a$ half, each from its own tape segment. The two $a$ halves are distinct invocations, with separate step sequences and stage values.

### 5.4 `subcycle`

The child runs $n$ times with $\Delta/n$, or adaptively under its own `limits` with the substep sequence recorded on the tape. The reverse runs the child's adjoint once per recorded substep, last first.

### 5.5 `every`

The tape records the firings. A non-firing invocation is the identity and has an identity adjoint. A firing invocation is the child's map, so its reverse is the child's adjoint at that point.

**`hold: "tendency"`.** At a firing at $t_c$, the held operator's tendency $\tau = f_H(u(t_c), p, t_c; F)$ is evaluated and stored, with $F$ the forcing buffers of the epoch containing $t_c$. Until the next firing it is added as a constant to the right-hand side of every sibling leaf: $f_{\text{sib}}(u) + \tau$. Treat $\tau$ as a parameter of those leaves with $\partial(f_{\text{sib}} + \tau)/\partial \tau = I$. In the reverse pass:
- Every stage of a sibling leaf that adds $\tau$ contributes its stage cotangent to $\bar\tau$:
  - $\kappa_i$ for explicit methods;
  - $\omega_i$ for SDIRK;
  - $\mu_i$ for Rosenbrock;
  - $\omega$ weighted by $h$ for the θ-method and IMEX Euler, matching where $f$ enters.

  In each case this is the term that would have gone to `vjp_p` for a parameter entering additively.
- $\tau$ has zero time gradient and does not enter $J$, so Rosenbrock's second-order and $f_t$ terms are unaffected.
- On reaching $t_c$, with every derivative at $(u(t_c), p, t_c; F)$:

  ```math
  \bar u(t_c) \mathrel{+}= J_H^\top \bar\tau, \qquad
  \bar p \mathrel{+}= f_{H,p}^\top \bar\tau, \qquad
  \bar F \mathrel{+}= f_{H,F}^\top \bar\tau ,
  ```

  then $\bar\tau \leftarrow 0$. $\bar F$ goes to the slots of $t_c$'s epoch, and from them to provider records as in §6.3.

### 5.6 `frozen`

The operator's tendency is evaluated once at the start of the enclosing step, at $u_n$, and held across all stages (WRF `rk_addtend_dry`). This is §5.5 with the hold interval equal to one step of the enclosing node: $\bar\tau$ collects the stage cotangents of that step, and then, with every derivative at $(u_n, p, t_n; F)$,

```math
\lambda_n \mathrel{+}= J_{\text{fr}}^\top\bar\tau, \qquad
\bar p \mathrel{+}= f_{\text{fr},p}^\top\bar\tau, \qquad
\bar F \mathrel{+}= f_{\text{fr},F}^\top\bar\tau .
```

*Informative:* the per-step dot-product identity (§7.1) would not catch a missing term here, because its tangent side follows this section too.

### 5.7 `map` and domain clipping

A step map $u \leftarrow M(u, p, t, \Delta)$ has the reverse

```math
\bar u_{\text{before}} = \Big(\frac{\partial M}{\partial u}\Big)^{\!\top} \bar u_{\text{after}}, \qquad
\bar p \mathrel{+}= \Big(\frac{\partial M}{\partial p}\Big)^{\!\top} \bar u_{\text{after}} ,
```

evaluated with `map_vjp` at the pre-map state, and with every branch (`ifelse`, `max`, `min`, and masks such as iceberg removal or calving) frozen at the value the tape recorded. A map acting on parameters (parameter `update` rules) is the same with the roles of $u$ and $p$ exchanged.

**Domain clipping** (`on_violation: "clip"`, architecture §5.3) is the map $u_j \leftarrow \max(u_j, 0)$ on the listed DOFs, applied to the accepted state. Its adjoint is the recorded mask $m_j = [u_j \ge 0]$ before the clip: $\bar u_{\text{before}} = m \odot \bar u_{\text{after}}$. Ties at exactly $0$ keep the value and pass the cotangent. `reject` is a controller decision and has no adjoint.

### 5.8 `bind_dt`

`bind_dt` sets a model parameter to the step actually taken. That step is a tape constant (§2.2), so the bound parameter is a constant of the frozen-tape map:
- No cotangent is accumulated for it.
- A `wrt` that names a bound parameter is refused by the planner.

In forward sensitivities with `dt_tangents = true`, the bound parameter carries the tangent of $h$. This is consistent with §2.3.

### 5.9 `split_explicit` (post-v1 implementation, M7)

The forward is Wicker–Skamarock RK3 on the slow operators, with forward–backward acoustic substeps for the fast operators inside each stage (architecture §4.3). Its adjoint is the composition of:
- the RK3 stage adjoints (§4.1, with each stage's output defined by the acoustic integration rather than a single $f$ evaluation);
- the per-substep adjoints of the forward–backward scheme, whose vertically implicit part with `epssm` off-centring is a θ-type step (§4.5);
- the `frozen` tendencies (§5.6).

The exact forward arithmetic is spec/methods.md §17 (D175). Its adjoint is not implemented: a run config with `adjoint` and a `split_explicit` node is refused (`unsupported_split_explicit`).

### 5.10 `coupled`

Without algebraic operators, `coupled` is a single leaf on the summed operators, and its adjoint is the family's. With `imex`, it is §4.4.

With algebraic operators it is a semi-explicit index-1 DAE (D3b, D122; spec/methods.md §14). An invocation is the consistent initialization (§14.4), $z \leftarrow \zeta(u, p, t_0)$ solving $g(u, z, p, t_0) = 0$ with $u$ held, followed by the leaf's steps of $M y' = F(y, t)$ on $y = (u, z)$, $M = \operatorname{diag}(I, 0)$. Its adjoint, written out here (D127), is the exact derivative of that map on the frozen tape:

- **Rosenbrock steps** (§14.2) take §4.2's transformed-form adjoint with $\hat W = M/(h\gamma) - J$, the forward factors reused for the transposed solves, and one change: the forward step adds $M s_i$, $s_i = \sum_{j<i} (C_{ij}/h)\, k_j$, to the stage right-hand side, which drops the term on an algebraic row, so the reverse adds $(C_{ij}/h)\, M \mu_i$ to $\bar k_j$ (the algebraic rows of $\mu_i$ dropped) in place of $(C_{ij}/h)\, \mu_i$. $J = \partial F/\partial y$ is the forward step's (spec/methods.md §14.1), so $J(U_i)^\top \mu_i$ and the second-order term $\nabla_y \sum_i \mu_i^\top J(y_n)\, k_i$ run over the residual rows too. The second-order term needs `hess_u` of every operator not linear in $y$, the algebraic ones included; a plan's operators do not provide it before U8, so on a plan a Rosenbrock DAE adjoint is refused under the rule for any Rosenbrock adjoint (operator-interface.md §3).
- **ESDIRK steps** (§14.3) take §4.3's adjoint with $W_i = M - h\gamma J(Z_i)$ (solved as $(\sigma M - J(Z_i))^{-\top}$ times the right-hand side times $\sigma$, $\sigma = 1/(h\gamma)$), refactored at the converged stage. An explicit first stage is $z_1 = h F(y_n, t_n)$ on every row, so its $W_1 = I$ as before. The tangent of a stage (§7.1) solves the same matrix untransposed.
- Neither the error estimate (§14.3's $e = (M - h\gamma J)^{-1} M e_{\text{raw}}$, §14.2's) nor stiff accuracy enters: the step sequence is a tape constant.
- **The initialization** is §4.6's unbounded rule applied at the invocation's start, after the steps' adjoints: with $(\lambda_u, \lambda_z)$ the cotangent of the initialized state, $g_z^\top \mu = \lambda_z$, $\lambda_u \mathrel{-}= g_u^\top \mu$, $\bar p \mathrel{-}= g_p^\top \mu$, and the cotangent of the incoming $z$ is zero: it only starts the initialization's iteration (§4.6's warm start). $g_z$, $g_u$ are the residual's Jacobian document and $g_p^\top \mu$ its `vjp` document (§4.6). On the replay that recomputes the forward pass the initialization runs as the forward did, from the same state, so it gives the forward's $z$ bit for bit; at perturbed inputs it is then converged to roundoff (§7.2); a tangent is §4.6's implicit-function tangent.

A gradient with respect to a parameter also needs the term operators' parameter products ($f_p^\top \mu$), which plans do not emit before M4 (U7); until then a DAE leaf's parameter cotangents are those of any leaf whose operators provide no `vjp_p` (operator-interface.md §3, §8.3), and the planned DAE adjoint is taken with respect to the initial state.

## 6. Accumulation

### 6.1 Parameters

- $\bar p$ accumulates every term above that names $f_p$, $g_p$, a map's $\partial M/\partial p$ or $\nabla_p \varphi$, and the initial condition's term of §6.2.
- Scalar parameters reduce over shards and ranks in the fixed order of §6.4.
- Inactive parameters (planner classification, decisions §1.1) are never accumulated.
- **Parameters outside `wrt`.** The gradient holds an entry for every parameter, scalar and gridded alike (a gridded field has one entry per cell). The entry of a parameter that `wrt` does not match is NaN in both runtimes, even where the reverse pass could have computed a value for it, so that a value nobody asked for is never read as a derivative. A parameter bound by `bind_dt` is never matched (§5.8: a name is refused, a pattern skips it), so its entry is NaN too. Result files list only the entries of `wrt` (spec/toy-problems.md §3), and a check that weights the gradient by a direction (§7.2) sums over the entries of `wrt` only.

### 6.2 Initial state

$\bar u_0 = \lambda(t_0)$ after the whole reverse pass, including the `solve`-node and consistent-initialization contributions at $t_0$. It is the gradient with respect to the initial state itself, $\partial J/\partial u_0$ with the parameters and data held fixed.

**Through the initial condition (D287).** When the model's `ic` equations read a parameter, gridded field or data-fed parameter $\theta$ of `wrt` (directly or through observeds), the initial state is $u_0 = g(\theta)$, and the gradient with respect to $\theta$ is the total derivative of $J$: every term of §6.1 and §6.3 plus

$$\bar\theta \mathrel{+}= \left(\frac{\partial g}{\partial \theta}\right)^{\!\top} \bar u_0,$$

taken once, after the reverse pass, at $t_0$. For a data-fed parameter it goes to the records of the buffer in effect at $t_0$ (epoch 0's, the ones the initial state is evaluated with, spec/operator-interface.md §8.4.5), so a record that both the `ic` equations and the first epoch's steps read gets both parts. The product is the initial-condition document's (spec/plan.md §6.15). A state with no `ic` equation, or whose `ic` equation reads nothing of `wrt`, contributes nothing.

- **The data the products read** (D291). Every product of the initial condition reads each data-fed parameter `initial-condition.rhs.esm` declares as data with its buffer at $t_0$, the one the initial state is evaluated with, whichever of the products the plan gives: with `wrt` `["params:c"]` and $u_0 = c\,s$, $\partial u_0/\partial c$ is the provider's $s$, never its declared `default`. A runtime reads those parameters' data whether or not an operator reads them, and with no operator at all (a plan whose schedule is empty, D226); a `forcing:` entry that matches one takes its records from the same data.

- **No double counting.** $\bar u_0$ stays the partial derivative with respect to the initial state, and $\bar\theta$ already holds the part through $u_0$. A user who perturbs $\theta$ and also perturbs $u_0$ independently, $\delta J = \bar u_0 \cdot \delta u_0 + \bar\theta \cdot \delta\theta$, where $\delta u_0$ is the perturbation beyond what $\delta\theta$ gives through the `ic` equations; adding $\bar u_0 \cdot (\partial g/\partial\theta)\,\delta\theta$ again would count it twice.
- **When the term applies.** Only when the run evaluated the `ic` equations: it started at the plan's $t_0$ from the plan's initial state with the plan's parameters, bit for bit (the initial state the runtime computed from the `ic` equations when it loaded the plan). A run from a restart file (spec/tape.md §6) or from an initial state or parameters the caller gave takes its initial state as given: there is no such term, and $\bar\theta$ holds only §6.1's and §6.3's terms. A runtime decides it by that comparison; an adjoint run never resumes from a restart file (spec/run-config.md §7.3).
- **Refusals.** An `ic` equation that reads another state whose own `ic` equation reads something of `wrt` (a chain of initial values) is refused, as is an initial-condition product EarthSciASTDiff cannot build (`unsupported_ic_adjoint`, naming the parameter). So is a `wrt` entry that the start reads in a model with an initialization system (esm-spec §11.4.3), whose solution would have to be differentiated. The term is never left out silently.
- **The dot-product identity (§7.1)** takes the same definition: the tangent of a replay from the plan's initial state moves $u_0$ by $(\partial g/\partial \theta)\,\delta\theta$ as well, evaluated through the initial-condition document with dual numbers (D279's path for fields and forcing records).

### 6.3 Gridded fields and forcing

- **Gridded fields** are array parameters (`fields:` in `wrt`; an emission-scale field on the model grid is reseact's, M4). `vjp_p` writes into an array-shaped $\bar p$, one entry per cell: the parameter products' output for an array parameter is array-shaped (U7, spec/plan.md §6.6). A runtime holds a field it differentiates as an input of the run, its elements beside the scalar parameters, rather than as a constant of the documents (spec/operator-interface.md §8.3). The tangent of the dot-product identity (§7.1) carries a field's direction like a scalar parameter's: Julia's dual evaluation takes the field's elements as states of a build of the document, since a live buffer holds Float64 only (spec/operator-interface.md §8.3, D279), so the identity is checked with directions in the field too.
- **Halo contributions.** A stencil leaf's reverse pass on a tile writes cotangents into halo cells that another tile or rank owns. These are summed into the owner by a reverse halo exchange, in a fixed order, before the owner's next adjoint stage.
- **Forcing gradients accumulate per provider record** (D5, D286), not per epoch. A data-fed parameter that a `forcing:` entry of `wrt` matches (spec/run-config.md §7.2) is differentiated with respect to each record its provider delivered to the run:
  - **The record.** Epoch $k$'s buffer of a discrete parameter holds the record whose anchor is at or before $B_k$ and, with `records` 2, its successor, stacked along the record axis (spec/operator-interface.md §8.4.1). The tape records, per epoch and parameter, the anchors of the records the buffer holds (spec/tape.md §2), so the map $r(\text{slot}, \text{epoch}, j)$ from record-axis position $j$ to record is a tape constant. A `const` parameter has one record for the whole run; its time is NaN (spec/operator-interface.md §8.4.6).
  - **The value differentiated** is the buffer's: the record after the provider's `unit_conversion`, `select` and the sample-to-buffer conversion (spec/operator-interface.md §8.4.2 step 3), on the grid and in the units the model receives it, column-major over the parameter's declared shape without its record axis. Regridding that the model writes in its own equations (reseact's NEI overlap, its GEOS-FP index shift) is part of $f$, so the gradient is on the data's grid whenever the model regrids that way.
  - **Accumulation.** `vjp_F` returns $f_F^\top v$ per slot, the record axis included (EarthSciASTDiff's product on the `forcing` axis, spec/plan.md §6.6), over the box of the slot the operator can write: its other elements are zero, so they are neither formed nor added. Each call adds its slot cotangent into the f64 accumulator of the record each record-axis position held in the call's epoch: $\bar F_{r} \mathrel{+}= \bar F_{\text{slot}}[j]$ with $r = r(\text{slot}, k, j)$, $k$ the epoch whose buffers the call took (spec/operator-interface.md §8.4.1; a right-end stage at $B_{k+1}$ takes epoch $k+1$'s for a two-record parameter, so its cotangent goes to epoch $k+1$'s records). The model's own time blend is inside $f$, so the chain rule into both bracketing records comes from `vjp_F` with no integrator logic; a record-axis position the blend weights by zero gets an exact zero.
  - **Completion.** A record's gradient is complete once the reverse pass has passed the start of the earliest epoch whose buffer holds it. Records therefore complete in descending time order (architecture §10, U12), and a runtime that writes them to files (spec/run-config.md §7.2) writes each when it completes and then drops it, so it holds only the records some epoch not yet passed still holds: at most two per two-record parameter. A runtime orders each parameter's records by that epoch start once, when the reverse pass begins, and completes them from the end, so completing looks at each record once and at one more per completion, not at every unfinished record each time (D291).
  - **The ends of the run.** A record read only for part of the run (the record at or before $t_0$, the successor read by the last epoch) gets the gradient of the part read. A record no epoch's buffer holds has no gradient: it is absent from the result, not zero. A record that some buffer holds only at a position the blend weights by zero (the successor of a two-record parameter in the epoch $[t_f, t_f]$, read only by the right-end stage at $t_f$) is present, with its exact gradient, which may be zero.
  - **Readers.** At this version the forcing cotangent is taken from the right-hand-side operators that leaves and `coupled` nodes advance, including through `every` holds and `frozen` entries (§5.5, §5.6). Step limits and switching documents decide only tape constants and send nothing. A matched parameter that a reader the author's own schedule or equations call for reads is refused (`unsupported_forcing_adjoint`, spec/run-config.md §8 rule 11), naming the parameter and the reader, until those readers get the forcing axis's products: a `solve` node's residual, an operator's held inputs (the author's splitting, D165), and a lagged, averaged or step-start document (`split_explicit`, itself refused under `adjoint`). An `ic` equation that reads a matched parameter is not refused: its part is §6.2's term through the initial condition (D287). Whether a gradient is available never depends on one of the planner's own optimization passes: a value a pass would move into another document that the author did not ask for (a kept value, D250; a handed-on value, D262; a solve invariant) stays in the documents that read it in a plan with `adjoint`, as D250 already does, so its forcing cotangent comes from those documents' products.

### 6.4 Fixed-order reductions and precision

- Every accumulation that sums contributions from several stages, shards, tiles or ranks uses a fixed order (D10):
  - stages ascending within a step;
  - shards in shard order;
  - tiles in tile order;
  - ranks in rank order, gathered at the root and broadcast.
- Adjoint accumulators ($\lambda$ where it crosses leaf boundaries, $\bar p$, $\bar F$, $\bar u_0$) are f64 (D18). Within a leaf, stage cotangents use the leaf's state precision, and are widened exactly on accumulation.
- Under D10 the gradient is bitwise reproducible for a fixed decomposition, and agrees to tolerance across decompositions.

## 7. Verification identities

These are what the conformance suite checks (architecture §10, §12 tier 2; M4 gate). Each is stated per leaf step or per combinator invocation, then for the whole run.

### 7.1 Dot-product identity

For a step map $\Phi_n$, random directions $(\delta u, \delta p, \delta F)$ and a random $\lambda_{n+1}$, let:
- the tangent $\delta u_{n+1}$ come from the frozen-tape tangent-linear step;
- $(\lambda_n, \bar p, \bar F)$ come from the adjoint step with $\bar p = \bar F = 0$ on entry.

$\delta p$ is nonzero only in the parameters of the run's `wrt`, and $\delta F$ only in the records of its `forcing:` parameters (§6.3): a direction is given per provider record, and each epoch's buffer takes the directions of the records it holds, so two epochs that hold one record move together. Julia's dual evaluation takes a matched parameter's buffer elements as states of another build of each document that reads it, as for a gridded field (§6.3, D279), and sets each call's from its epoch's records. $\bar p$ is the derivative with respect to those parameters, and an operator need not form the rest: a plan's parameter products cover only those (spec/plan.md §6.6, operator-interface.md §8.3). A parameter bound by `bind_dt` is never in `wrt` (§5.8).

Then

```math
\langle \lambda_{n+1}, \delta u_{n+1}\rangle = \langle \lambda_n, \delta u\rangle + \langle \bar p, \delta p\rangle + \langle \bar F, \delta F\rangle ,
```

with the mismatch scaled by the magnitude of the terms rather than of the sums, since with a random $\lambda$ either side can nearly cancel: by $\max\big(\sum_i |\lambda_{n+1,i}\,\delta u_{n+1,i}|,\ \sum_i |\lambda_{n,i}\,\delta u_i| + \sum_k |\bar p_k\,\delta p_k| + \sum_m |\bar F_m\,\delta F_m|\big)$:
- **≤ 1e-12** for steps without a linear solve and steps with direct f64 solves;
- **≤ 100 times `rtol`**, and never below 1e-12, where the leaf's solves are `gmres`'s. `rtol` bounds a residual, while the error of the solution, which is what enters here, can be larger by the matrix's condition number, so the bound is meant for well-conditioned test problems;
- **≤ 1e-12** with `factors: f32` and `refine` 2 or more on well-conditioned blocks, ≤ 1e-10 with `refine` 1, and ≤ 1e-6 with `refine` 0.

In the last two the tangent is that of the exact linear solutions, as the adjoint is (§4.2). A mismatch that is not a finite number fails the check.

The tangent side uses the same stage values and the same exact-stage linearization (§4.3) as the adjoint, so Newton tolerance does not enter.

Sources of the tangent:
- **Julia:** forward sensitivities with `dt_tangents = false` (§2.3).
- **Rust:** none in v1. Rust has no forward sensitivities (D36) and does not write a tangent-linear step per family. Rust adjoints are gated instead by agreement with Julia's gradient at tolerance (§7.5, conformance tier 3) (D44, D272). The exact dot-product gate of M4 is Julia's.

The same identity is checked for the composition over one macro step and over a whole run, through the combinators of §5.
For the whole run, Julia evaluates `functional_value` on the Dual replay to obtain the directional derivative of $\mathcal{J}$ independently of the adjoint's objective seed. The mismatch uses this scalar as the single term on the left.

### 7.2 Finite differences on the frozen tape

Check the directional derivative $\langle \nabla \mathcal{J}, (\delta u_0, \delta p, \delta F)\rangle$ against central differences of $\Phi_{\text{tape}}$, at several step sizes $\epsilon$. A pass shows the $O(\epsilon^2)$ trend down to the roundoff floor.

This check is a conformance check on small fixtures (`fd_gradient`, spec/toy-problems.md §2.1), not part of an adjoint gate (D272). The dot product of §7.1 compares the adjoint with an exact tangent of the same map to $10^{-12}$, and Rust's gradient is compared with Julia's (§7.5); central differences check the same derivative less precisely, at the cost of two replays per $\epsilon$.

The frozen-tape replay:
- holds $(t_n, h_n)$, every mask, branch and firing, and the epoch map at their recorded values;
- tightens implicit-stage and `solve`-node tolerances well below $\epsilon^2$. The adjoint is the exact implicit-function derivative, while finite differences of a loosely converged Newton carry an error of order tol/$\epsilon$. At M1 the replay converges every implicit stage to roundoff; how is implementation-defined. *Informative:* Julia runs the forward Newton iteration (spec/methods.md §5.2) and then full Newton, with $J$ refactored at each iterate, until the increment stops shrinking; Rust runs the iteration with the forward $M$, applying every increment, until the increment norm is below $10^{-12}$, three iterations in a row fail to go below the smallest norm so far, or 100 iterations have run; the stage counts as converged when that smallest norm is below $10^{-6}$.

**Accuracy of implicit adjoints.** The replay's finite differences differentiate the map with exact stages. The adjoint differentiates the exact stage equations, but at the stages the forward Newton iteration converged to, so for SDIRK, θ and IMEX steps it is exact only up to the Newton tolerance (the contract at the top of this chapter). Measured: BackwardEuler on stiff van der Pol at the default `reltol` $10^{-3}$ differs from finite differences by $1.25\cdot10^{-6}$ relative; an adaptive SDIRK leaf on non-stiff van der Pol at `reltol` $10^{-5}$ by up to $3\cdot10^{-6}$ on a direction whose derivative is small. This is why the M1 conformance cases check implicit gradients on a linear problem (`forced_decay`, where Newton converges to roundoff), or at a `reltol` no looser than the `fd_gradient` `rtol` (stiff van der Pol at $10^{-6}$).

Fixtures are scaled so a good $\epsilon$ exists. In the conformance check (spec/toy-problems.md §2.1):
- a direction's component for an input whose value is zero is scaled by that input's largest magnitude over the run's outputs and checkpoints, not by 1, so a perturbation of a species that starts at zero stays within the problem's range (Robertson's $y_2$ perturbed by $10^{-3}$ diverges);
- each direction's error is relative to its own directional derivative, or to $10^{-3}$ times the largest directional derivative over the case's directions if that is larger, since some are exactly zero (in `advection_reaction`, $\partial\mathcal J/\partial v = 0$ because transport conserves mass). A direction whose derivative is small is still checked on its own scale: a single parameter's gradient with the wrong sign or 100 times too large fails at `rtol` $10^{-6}$ even when its derivative is $10^{-6}$ of the largest.

reseact's "never validate at the default initial condition" applies: perturb from sampled non-default states.

### 7.3 Oracles (D31)

- **`SciMLSensitivity.ReverseDiffAdjoint`** through OrdinaryDiffEq's own implementation of the same method, on toy problems, for every family:
  - `Rosenbrock23`, `SSPRK43`, and `TRBDF2(autodiff=false)` as named in architecture §5;
  - one representative per remaining v1 family.

  Both sides must differentiate the same map. The OrdinaryDiffEq solve therefore runs with `adaptive = false` and the tape's step sequence imposed (`dt` and `tstops` from the tape). *Assumption:* ReverseDiff through an adaptive solve would also differentiate the controller, which this spec excludes. ReverseDiff differentiates TRBDF2's Newton iterations, so agreement for implicit families is at the Newton tolerance; OrdinaryDiffEq's SDIRK methods run with `NLNewton(κ = 1e-6)` here as in the `oracle` check (spec/toy-problems.md §2.1). OrdinaryDiffEq's TRBDF2 and Kvaerno methods also take each step's explicit first stage from the previous step's last stage, which equals $f(u_n)$ only to the Newton tolerance (spec/methods.md §5), so the same bound applies to their forward trajectories. OrdinaryDiffEq's Kvaerno3/4 evaluate stage 2 at the wrong time (spec/methods.md §5.4), so they are oracles only on autonomous problems.
  ReverseDiff tapes every scalar operation of OrdinaryDiffEq's dense LU, about $N^3$ per step for $N$ states. When $N^3$ times the number of steps exceeds $10^7$ (photostationary_cells with Rosenbrock23: 49 states over 733 steps), the check differentiates the same OrdinaryDiffEq solve, with the same method, imposed steps and map, in forward mode with ForwardDiff instead, and says so.
  ReverseDiffAdjoint through OrdinaryDiffEqSDIRK 2.9.8's Kvaerno4 returns an exactly zero gradient (`van_der_pol.stiff.Kvaerno4.adaptive`, for $u_0$ and $p$, where ForwardDiff through the same solve and our adjoint agree to $10^{-8}$). For Kvaerno4 the check therefore also uses ForwardDiff through the same OrdinaryDiffEq solve, and says so in its output. Through TRBDF2, ReverseDiffAdjoint works. Not reported upstream.
  *Informative.* ReverseDiff through OrdinaryDiffEqRosenbrock 2.7.5 fails: its out-of-place cache types `JacReuseState.cached_dT` (`rosenbrock_caches.jl:51`) like the state, a `TrackedArray`, and the in-place path fails in LinearSolve's typed cache. The Julia oracle therefore makes `tgrad` a ReverseDiff primitive whose pullback uses ForwardDiff Jacobians of `ft`.
- **Enzyme on a whole step** (Julia, decisions §1.4 option B), for the same toy problems and as a fallback oracle for any leaf.

### 7.4 Bitwise replay

Under D10, replaying a macro step from its checkpoint with the controller on reproduces the forward step sequence bitwise. Two checks:
- The replayed end state MUST equal the next checkpoint bit for bit (reseact had to use 1e-6).
- Per-cell step counts or hashes MUST match the tape.

A mismatch is an error, not a tolerance failure.

### 7.5 Cross-language

Julia and Rust gradients for the same plan agree to tolerance (conformance tier 3). They are not required to agree bitwise, because the transposed-solve routes (§4.3) and libm functions may differ.

## 8. Open questions and assumptions, collected

Decided on 2026-10-23 and recorded as D39–D44: which leaf integrates the integral term (§2.1), the two forward-sensitivity modes and `Dual` numbers in the f64 norm (§2.3), SDIRK transposed solves (§4.3), IMEX Euler's converged default (§4.4), and Rust's adjoint gate (§7.1).

Remaining:

1. *Assumption:* ReverseDiffAdjoint is run with the tape's step sequence imposed, so it does not differentiate the controller (§7.3).
2. *Open question:* the integral term on an IMEX Euler leaf (§2.1). $q' = \psi(u)$ can be put in the explicit part, $\Delta q = h\,\psi(u_n)$, or in the implicit part, $\Delta q = h\,\psi(u_{n+1})$, and the two give different quadratures. Until it is decided, a functional with an integral term on an IMEX Euler leaf is refused.
